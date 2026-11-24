"""Single decode pass: cuts + keyframes + quality + motion + scene groups for one film.

Memory is bounded: only the current shot's ~2 fps samples (384 px frames, thinned for very long shots)
and a few pending frames for the detector look-ahead are kept.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..library.db import KeyframeRecord, ShotRecord
from .decode import FrameReader, probe_video
from .keyframes import keyframe_targets, pick_samples, write_jpeg
from .quality import SampleMetrics, sample_metrics, shot_flags
from .scenes import colour_signature, group_scenes
from .shots import CutDetector, CutSettings, FrameStat

SAMPLE_MS = 500
MAX_SAMPLES = 240
THUMB_WIDTH = 384


@dataclass
class FilmAnalysis:
    shots: list[ShotRecord]
    keyframes: list[KeyframeRecord]
    duration_ms: int
    frames: int
    hwaccel: str | None
    elapsed_s: float


@dataclass
class _Shot:
    start_ms: int
    sample_ms: int = SAMPLE_MS
    samples: list = field(default_factory=list)  # (t_ms, frame, SampleMetrics)
    last: tuple | None = None
    frames: int = 0
    black: int = 0
    motion_sum: float = 0.0
    motion_n: int = 0

    def add(self, stat: FrameStat, frame: np.ndarray, first: bool) -> None:
        self.frames += 1
        self.black += stat.black
        if not first:
            self.motion_sum += stat.motion
            self.motion_n += 1
        if not self.samples or stat.t_ms - self.samples[-1][0] >= self.sample_ms:
            self.samples.append((stat.t_ms, frame, sample_metrics(frame)))
            if len(self.samples) > MAX_SAMPLES:
                self.samples = self.samples[::2]
                self.sample_ms *= 2
            self.last = None
        else:
            self.last = (stat.t_ms, frame)


def analyze_film(path: str | Path, thumbs_dir: Path, thumbs_rel: str, *, settings: CutSettings = CutSettings(),
                 hwaccel: str = "none", progress=None) -> FilmAnalysis:
    """Analyse one film. JPEGs go to `thumbs_dir`; KeyframeRecord.thumb_path = f"{thumbs_rel}/{name}"."""
    t0 = time.time()
    probe = probe_video(path)
    reader = FrameReader(path, THUMB_WIDTH, hwaccel=hwaccel, probe=probe)
    det = CutDetector(settings)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    closed: list[tuple[int, int, list, int, float, list]] = []  # start, end, metrics, black_frac, motion, sig
    keyframes: list[KeyframeRecord] = []
    cur: _Shot | None = None
    pending: deque[tuple[FrameStat, np.ndarray]] = deque()
    last_t = 0
    dts: deque[int] = deque(maxlen=50)

    def close(shot: _Shot, end_ms: int) -> None:
        idx = len(closed)
        samples = shot.samples + ([(shot.last[0], shot.last[1], None)] if shot.last else [])
        times = [s[0] for s in samples]
        picks = pick_samples(times, keyframe_targets(shot.start_ms, end_ms))
        frames = []
        for p in picks:
            t, frame, _ = samples[p]
            name = f"{idx:05d}_{t:09d}.jpg"
            write_jpeg(thumbs_dir / name, frame)
            keyframes.append(KeyframeRecord(idx, t, f"{thumbs_rel}/{name}"))
            frames.append(frame)
        metrics = [s[2] for s in shot.samples if s[2] is not None]
        motion = shot.motion_sum / shot.motion_n if shot.motion_n else 0.0
        closed.append((shot.start_ms, end_ms, metrics, shot.black / max(shot.frames, 1), motion,
                       colour_signature(frames)))

    def assign(stat: FrameStat, frame: np.ndarray, is_cut: bool) -> None:
        nonlocal cur
        if cur is None:
            cur = _Shot(stat.t_ms)
            cur.add(stat, frame, True)
            return
        if is_cut:
            close(cur, stat.t_ms)
            cur = _Shot(stat.t_ms)
        cur.add(stat, frame, is_cut)

    cuts: set[int] = set()
    for t_ms, frame in reader:
        if reader.frames > 1:
            dts.append(t_ms - last_t)
        last_t = t_ms
        stat = det.analyse(frame, t_ms)
        cuts.update(det.push(stat))
        pending.append((stat, frame))
        while pending and pending[0][0].i <= stat.i - settings.window:
            s, f = pending.popleft()
            assign(s, f, s.i in cuts)
        if progress and stat.i % 5000 == 0 and stat.i:
            progress(t_ms)
    cuts.update(det.flush())
    while pending:
        s, f = pending.popleft()
        assign(s, f, s.i in cuts)
    if cur is None:
        raise RuntimeError(f"no frames decoded from {path}")
    frame_dur = int(np.median(dts)) if dts else 40
    end_ms = max(last_t + frame_dur, min(probe.duration_ms, last_t + 10 * frame_dur))
    close(cur, end_ms)

    # merge a trailing too-short shot into its predecessor
    if len(closed) > 1 and closed[-1][1] - closed[-1][0] < settings.min_shot_ms:
        a, b = closed[-2], closed.pop()
        closed[-1] = (a[0], b[1], a[2] + b[2], a[3], a[4], a[5])
        last_idx = len(closed)
        keyframes = [KeyframeRecord(k.shot_idx - 1 if k.shot_idx == last_idx else k.shot_idx, k.t_ms, k.thumb_path)
                     for k in keyframes]

    film_ms = max(probe.duration_ms, end_ms)
    shots: list[ShotRecord] = []
    for i, (start, end, metrics, black_frac, motion, _) in enumerate(closed):
        flags, q = shot_flags(start_ms=start, end_ms=end, film_ms=film_ms, black_frac=black_frac, motion=motion,
                              samples=metrics)
        shots.append(ShotRecord(i, start, end, flags, q, round(motion, 3)))
    groups = group_scenes([c[5] for c in closed], ["black" in s.flags for s in shots])
    for s, g in zip(shots, groups):
        s.scene_group = g
    return FilmAnalysis(shots, keyframes, film_ms, reader.frames, reader.used_hwaccel, time.time() - t0)
