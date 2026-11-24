"""Index a set of source films into the library (stage `shots`).

Per film: fingerprint -> source row -> (cache hit if stage `shots` == SHOTS_STAGE_VERSION) -> one decode
pass in a worker process -> thumbs written to sources/<id>/thumbs.tmp -> swapped to thumbs/ -> one DB
transaction replaces shots/keyframes and marks the stage. The stage is cleared before work starts, so a
run killed mid-film leaves the film "not done" and the next run redoes it from scratch.

Later stages (embeddings, faces) record their own versions in sources.stages; replacing shots drops them.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..library.db import Library, Source, UNUSABLE_FLAGS
from ..library.fingerprint import fingerprint_file
from ..media import collect_sources
from ..timebase import fps_to_str
from . import keyframes as _kf, quality as _q, scenes as _sc
from .analyze import SAMPLE_MS, THUMB_WIDTH, FilmAnalysis, analyze_film
from .decode import probe_video
from .shots import CutSettings

SHOTS_STAGE = "shots"
SHOTS_VERSION = 1


def stage_version(settings: CutSettings = CutSettings()) -> str:
    """Version string stored in sources.stages['shots']; changes with code version or any setting."""
    cfg = {"cut": settings.as_dict(), "sample_ms": SAMPLE_MS, "thumb_w": THUMB_WIDTH,
           "q": [_q.BLUR_VAR, _q.STATIC_MOTION, _q.DARK_LUMA, _q.SHORT_MS, _q.EDGE_ZONE],
           "kf": [_kf.JPEG_QUALITY, _kf.MAX_KEYFRAMES], "sc": [_sc.WINDOW, _sc.SIM_THRESHOLD]}
    digest = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    return f"{SHOTS_VERSION}-{digest}"


@dataclass
class IndexResult:
    path: str
    source_id: int | None
    title: str
    status: str  # 'indexed' | 'cached' | 'failed'
    duration_ms: int = 0
    shots: int = 0
    usable_shots: int = 0
    keyframes: int = 0
    elapsed_s: float = 0.0
    error: str = ""

    @property
    def realtime_x(self) -> float:
        return (self.duration_ms / 1000) / self.elapsed_s if self.elapsed_s > 0 else 0.0

    def summary(self) -> str:
        if self.status == "failed":
            return f"[failed] {self.title}: {self.error}"
        extra = f", {self.elapsed_s:.1f} s, {self.realtime_x:.1f}x realtime" if self.status == "indexed" else ""
        return (f"[{self.status}] {self.title} (id {self.source_id}): duration {self.duration_ms / 60000:.1f} min, "
                f"{self.shots} shots, {self.usable_shots} usable, {self.keyframes} keyframes{extra}")


def _worker(path: str, tmp_dir: str, thumbs_rel: str, settings: CutSettings, hwaccel: str) -> FilmAnalysis:
    return analyze_film(path, Path(tmp_dir), thumbs_rel, settings=settings, hwaccel=hwaccel)


def _stats(lib: Library, src: Source, status: str, elapsed: float = 0.0) -> IndexResult:
    shots = lib.get_shots(src.id)
    kf = lib.conn.execute("SELECT COUNT(*) FROM keyframes WHERE source_id=?", (src.id,)).fetchone()[0]
    return IndexResult(src.path, src.id, src.title, status, src.duration_ms, len(shots),
                       sum(1 for s in shots if not (s.flags & UNUSABLE_FLAGS)), kf, elapsed)


def index_sources(paths: list[str | Path], library_dir: str | Path, workers: int = 2,
                  progress: Callable[[str], None] | None = print, *, force: bool = False,
                  settings: CutSettings = CutSettings(), hwaccel: str = "none") -> list[IndexResult]:
    """Index all video files under `paths`. Returns one IndexResult per unique source (input order).

    hwaccel: 'none' (default; CPU decode benchmarked faster for 384 px output), 'cuda' or 'auto'
    (falls back to CPU if hardware decode fails).
    """
    say = progress or (lambda _m: None)
    version = stage_version(settings)
    files = collect_sources(paths)
    results: dict[int, IndexResult] = {}
    order: list[int] = []
    todo: list[Source] = []
    with Library.open(library_dir) as lib:
        for f in files:
            try:
                fp = fingerprint_file(f)
                existing = lib.find_source(fp)
                if existing is None:
                    p = probe_video(f)
                    src, _ = lib.get_or_create_source(f, fp, duration_ms=p.duration_ms,
                                                      fps=fps_to_str(p.fps) if p.fps else None,
                                                      width=p.width, height=p.height)
                else:
                    src, _ = lib.get_or_create_source(f, fp, duration_ms=existing.duration_ms, fps=existing.fps,
                                                      width=existing.width, height=existing.height)
            except Exception as e:  # unreadable file: report, continue with the others
                r = IndexResult(str(f), None, f.name, "failed", error=str(e)[:300])
                say(r.summary())
                key = -1 - len(order)  # negative keys for files without a source row
                results[key] = r
                order.append(key)
                continue
            if src.id in results or src.id in [s.id for s in todo]:
                continue  # same content listed twice
            order.append(src.id)
            if not force and src.stages.get(SHOTS_STAGE) == version:
                results[src.id] = _stats(lib, src, "cached")
                say(results[src.id].summary())
            else:
                lib.clear_stage(src.id, SHOTS_STAGE)
                todo.append(src)

        def finish(src: Source, analysis: FilmAnalysis) -> None:
            sdir = lib.source_dir(src.id)
            tmp, final = sdir / "thumbs.tmp", sdir / "thumbs"
            if final.exists():
                shutil.rmtree(final)
            tmp.rename(final)
            lib.replace_shots_and_keyframes(src.id, analysis.shots, analysis.keyframes, SHOTS_STAGE, version)
            results[src.id] = _stats(lib, lib.get_source(src.id), "indexed", analysis.elapsed_s)
            say(results[src.id].summary())

        def fail(src: Source, e: Exception) -> None:
            results[src.id] = IndexResult(src.path, src.id, src.title, "failed", src.duration_ms, error=str(e)[:300])
            say(results[src.id].summary())

        jobs = []
        for src in todo:
            sdir = lib.source_dir(src.id)
            tmp = sdir / "thumbs.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            jobs.append((src, (src.path, str(tmp), f"sources/{src.id}/thumbs", settings, hwaccel)))
            say(f"indexing {src.title} ({src.duration_ms / 60000:.1f} min) ...")
        if workers <= 1 or len(jobs) <= 1:
            for src, args in jobs:
                try:
                    finish(src, _worker(*args))
                except Exception as e:
                    fail(src, e)
        elif jobs:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
                futs = {pool.submit(_worker, *args): src for src, args in jobs}
                for fut in as_completed(futs):
                    src = futs[fut]
                    try:
                        finish(src, fut.result())
                    except Exception as e:
                        fail(src, e)
    return [results[i] for i in order if i in results]
