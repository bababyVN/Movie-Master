"""Core Video Pool & Scene Catalog: download focused source videos once, slice into clean shots, and match to beats."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..schema import AssetRef, ProjectPlan, StoryBeat
from ..srt_aligner import SrtCue, parse_srt
from .hunter import _safe_name, search_youtube_candidates
from .media_prep import crop_black_bars_if_needed, probe_video_info

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
_NOISE_TITLE_RE = re.compile(
    r"\b(reaction|podcast|review|explained|top 10|ranking|recap|essay|parody|trailer reaction)\b",
    re.IGNORECASE,
)


@dataclass
class PoolShot:
    shot_id: int
    source_path: str
    source_url: str
    source_title: str
    start_ms: int
    end_ms: int
    width: int
    height: int
    thumb_path: str = ""
    subtitle_text: str = ""
    tags: list[str] = field(default_factory=list)
    description: str = ""
    clean: bool = True  # False if black, burned-in text, or talking-head YouTuber

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @classmethod
    def from_dict(cls, data: dict) -> "PoolShot":
        return cls(**data)


@dataclass
class VideoPoolCatalog:
    topic: str
    sources: list[dict] = field(default_factory=list)
    shots: list[PoolShot] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {"topic": self.topic, "sources": self.sources, "shots": [asdict(s) for s in self.shots]},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "VideoPoolCatalog":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(
            topic=str(data.get("topic", "")),
            sources=list(data.get("sources") or []),
            shots=[PoolShot.from_dict(s) for s in (data.get("shots") or [])],
        )


def download_pool_video(video_url: str, dest_dir: Path, filename_hint: str, max_height: int = 720) -> tuple[Path, Path | None]:
    """Download a full core source video (video-only <=max_height + English SRT if available) once into the pool."""
    import yt_dlp

    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = dest_dir / _safe_name(filename_hint, 60)
    existing = next(iter(sorted(dest_dir.glob(f"{stem.name}.mp4"))), None)
    if existing and existing.is_file() and existing.stat().st_size >= 100_000:
        srt = existing.with_suffix(".srt")
        return existing, (srt if srt.is_file() else None)

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "outtmpl": str(stem) + ".%(ext)s",
        "format": f"bv*[height<={max_height}][vcodec^=avc1]/bv*[height<={max_height}]/b[height<={max_height}]",
        "merge_output_format": "mp4",
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en"],
        "subtitlesformat": "srt/best",
        "overwrites": False,
        "retries": 2,
        "socket_timeout": 25,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_url, download=True)
        saved = Path(ydl.prepare_filename(info))
    if not saved.is_file():
        saved = next(iter(sorted(dest_dir.glob(f"{stem.name}.*"))), saved)
    target_mp4 = stem.with_suffix(".mp4")
    if saved.is_file() and saved != target_mp4:
        if saved.suffix.lower() != ".mp4":
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg:
                subprocess.run(
                    [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(saved), "-an", "-c:v", "copy", str(target_mp4)],
                    check=True,
                    timeout=60,
                )
                saved.unlink(missing_ok=True)
            else:
                saved.replace(target_mp4)
        else:
            saved.replace(target_mp4)

    if not target_mp4.is_file() or target_mp4.stat().st_size < 100_000:
        target_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"Pool download failed or empty for {video_url}")

    clean_path, cropped = crop_black_bars_if_needed(target_mp4)
    if cropped and clean_path != target_mp4:
        clean_path.replace(target_mp4)

    srt_out = target_mp4.with_suffix(".srt")
    for cand in dest_dir.glob(f"{stem.name}*.srt"):
        if cand != srt_out and not srt_out.is_file():
            cand.replace(srt_out)
    return target_mp4, (srt_out if srt_out.is_file() else None)


def discover_and_fetch_pool(
    queries: list[str],
    pool_dir: Path,
    *,
    max_sources: int = 5,
    min_s: int = 45,
    max_s: int = 900,
    progress: Callable[[str], None] = print,
) -> list[dict]:
    """Search YouTube for core episode/scene/interview sources and download them into `pool_dir`."""
    sources: list[dict] = []
    seen_ids: set[str] = set()
    for q in queries:
        if len(sources) >= max_sources:
            break
        try:
            hits = search_youtube_candidates(q, max_results=6, min_s=min_s, max_s=max_s)
        except Exception as exc:
            progress(f"pool search failed for {q!r}: {exc}")
            continue
        for hit in hits:
            if len(sources) >= max_sources:
                break
            vid = hit.get("id") or hit["url"]
            if vid in seen_ids or _NOISE_TITLE_RE.search(hit["title"]):
                continue
            seen_ids.add(vid)
            try:
                progress(f"pool: downloading '{hit['title'][:60]}' ...")
                mp4_path, srt_path = download_pool_video(hit["url"], pool_dir, f"{vid}_{hit['title'][:35]}")
                sources.append(
                    {
                        "id": vid,
                        "title": hit["title"],
                        "url": hit["url"],
                        "path": str(mp4_path.resolve()),
                        "srt_path": str(srt_path.resolve()) if srt_path else "",
                        "query": q,
                    }
                )
            except Exception as exc:
                progress(f"pool: skipped '{hit['title'][:45]}' ({exc})")
    return sources


def detect_scene_cuts_ms(video_path: Path, threshold: float = 0.30, min_shot_ms: int = 3200, max_shot_ms: int = 9000) -> list[tuple[int, int]]:
    """Detect shot boundaries via FFmpeg scene filter; subdivides overly long shots cleanly."""
    w, h, dur_ms = probe_video_info(video_path)
    if dur_ms <= 0:
        return []
    ffmpeg = shutil.which("ffmpeg")
    cuts_ms = [0]
    if ffmpeg:
        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-i", str(video_path),
            "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo",
            "-f", "null", "-",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            for m in _PTS_TIME_RE.finditer(res.stderr):
                t_ms = int(float(m.group(1)) * 1000)
                if t_ms - cuts_ms[-1] >= min_shot_ms and dur_ms - t_ms >= 2000:
                    cuts_ms.append(t_ms)
        except subprocess.TimeoutExpired:
            pass
    cuts_ms.append(dur_ms)

    # Subdivide long shots (> max_shot_ms) into usable 4.5-6.5s chunks
    intervals: list[tuple[int, int]] = []
    for a, b in zip(cuts_ms, cuts_ms[1:]):
        if b - a < min_shot_ms:
            continue
        cursor = a
        while b - cursor > max_shot_ms:
            intervals.append((cursor, cursor + 5500))
            cursor += 5500
        if b - cursor >= min_shot_ms:
            intervals.append((cursor, b))
        elif intervals:
            prev_a, _ = intervals[-1]
            intervals[-1] = (prev_a, b)
    return intervals


def _extract_mid_thumb(video_path: Path, mid_ms: int, out_jpg: Path) -> tuple[bool, float]:
    """Extract a 320x180 JPEG at mid_ms and return (ok, mean_luma)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False, 0.0
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-ss", f"{mid_ms / 1000:.3f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", "scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2:black",
        str(out_jpg),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if res.returncode != 0 or not out_jpg.is_file():
        return False, 0.0
    with Image.open(out_jpg) as im:
        luma = float(np.asarray(im.convert("L"), dtype=np.float32).mean())
    return True, luma


def index_video_pool(
    sources: list[dict],
    pool_dir: Path,
    *,
    topic: str = "",
    max_shots_per_source: int = 28,
) -> VideoPoolCatalog:
    """Slice downloaded/local pool videos into clean, thumbnailed PoolShots with SRT context."""
    thumbs_dir = pool_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    catalog = VideoPoolCatalog(topic=topic, sources=sources)
    shot_id = 1

    for src in sources:
        vpath = Path(src["path"])
        if not vpath.is_file():
            continue
        w, h, _ = probe_video_info(vpath)
        srt_cues: list[SrtCue] = []
        srt_path = Path(src["srt_path"]) if src.get("srt_path") else vpath.with_suffix(".srt")
        if srt_path.is_file():
            try:
                srt_cues = parse_srt(srt_path)
            except Exception:
                srt_cues = []

        intervals = detect_scene_cuts_ms(vpath)
        # Sample evenly if a long video has too many shots
        if len(intervals) > max_shots_per_source:
            step = len(intervals) / max_shots_per_source
            intervals = [intervals[int(i * step)] for i in range(max_shots_per_source)]

        for start_ms, end_ms in intervals:
            mid_ms = (start_ms + end_ms) // 2
            thumb_file = thumbs_dir / f"shot_{shot_id:04d}.jpg"
            ok, luma = _extract_mid_thumb(vpath, mid_ms, thumb_file)
            if not ok or luma < 16.0:
                thumb_file.unlink(missing_ok=True)
                continue
            sub_txt = " ".join(
                c.text for c in srt_cues if c.end_ms >= start_ms and c.start_ms <= end_ms
            ).strip()[:240]
            catalog.shots.append(
                PoolShot(
                    shot_id=shot_id,
                    source_path=str(vpath.resolve()),
                    source_url=str(src.get("url", "")),
                    source_title=str(src.get("title", vpath.stem)),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    width=w,
                    height=h,
                    thumb_path=str(thumb_file.resolve()),
                    subtitle_text=sub_txt,
                    tags=[t for t in re.findall(r"[a-z0-9]{3,}", f"{src.get('title', '')} {src.get('query', '')}".lower())],
                    description=f"{src.get('title', vpath.stem)} ({start_ms // 1000}s-{end_ms // 1000}s)",
                    clean=True,
                )
            )
            shot_id += 1
    return catalog


def build_pool_catalog_sheets(catalog: VideoPoolCatalog, out_dir: Path, per_sheet: int = 20) -> list[Path]:
    """Render compact contact sheets of indexed pool shots for Gemini or Antigravity Agent tagging."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_shots = [s for s in catalog.shots if s.clean and Path(s.thumb_path).is_file()]
    sheets: list[Path] = []
    cols = 4
    tile_w, tile_h = 300, 168
    pad_y = 34
    font = ImageFont.load_default()

    for idx in range(0, len(clean_shots), per_sheet):
        batch = clean_shots[idx:idx + per_sheet]
        rows = (len(batch) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * (tile_w + 10) + 10, rows * (tile_h + pad_y) + 10), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        for j, shot in enumerate(batch):
            r, c = divmod(j, cols)
            x = 10 + c * (tile_w + 10)
            y = 10 + r * (tile_h + pad_y)
            with Image.open(shot.thumb_path) as im:
                rgb = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(rgb, (x, y))
            caption = f"S{shot.shot_id} ({shot.duration_ms / 1000:.1f}s) {shot.source_title[:28]}"
            draw.text((x + 2, y + tile_h + 4), caption, fill=(235, 235, 240), font=font)
        sheet_path = out_dir / f"pool_sheet_{idx // per_sheet + 1:03d}.jpg"
        canvas.save(sheet_path, "JPEG", quality=88)
        sheets.append(sheet_path)
    return sheets


def tag_pool_with_gemini(
    catalog: VideoPoolCatalog,
    sheets_dir: Path,
    *,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> int:
    """Use Gemini Vision on pool contact sheets to mark clean vs bad shots and add scene descriptions."""
    sheets = build_pool_catalog_sheets(catalog, sheets_dir, per_sheet=20)
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key or not sheets:
        return 0
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    by_id = {s.shot_id: s for s in catalog.shots}
    tagged = 0
    clean_shots = [s for s in catalog.shots if s.clean and Path(s.thumb_path).is_file()]

    for idx, sheet_path in enumerate(sheets):
        batch = clean_shots[idx * 20:(idx + 1) * 20]
        prompt = (
            "You are indexing movie/documentary B-roll shots for an editor.\n"
            "For EACH shot S<id> in this contact sheet, return JSON:\n"
            '{"shots": [{"shot_id": 1, "clean": true, "description": "short visible scene/character", "tags": ["spock", "bridge"]}]}\n'
            "Set clean=false if the frame is a modern talking-head YouTuber, title card, black/blank, or has large burned-in subtitles/watermarks.\n"
            "SHOT IDS: " + ", ".join(f"S{s.shot_id}" for s in batch)
        )
        img_bytes = sheet_path.read_bytes()
        resp = client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), prompt],
        )
        m = re.search(r"\{.*\}", resp.text or "", re.DOTALL)
        if not m:
            continue
        for row in json.loads(m.group(0)).get("shots") or []:
            shot = by_id.get(int(row.get("shot_id", -1)))
            if not shot:
                continue
            shot.clean = bool(row.get("clean", True))
            if row.get("description"):
                shot.description = str(row["description"])
            if row.get("tags"):
                shot.tags = [str(t).lower() for t in row["tags"]]
            tagged += 1
    return tagged


def _kw(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def match_beats_to_pool(
    plan: ProjectPlan,
    catalog: VideoPoolCatalog,
    *,
    max_photo_share: float = 0.25,
) -> dict[str, int]:
    """Match storyboard beats to clean PoolShots prioritizing ~75-85% moving video B-roll with zero shot reuse."""
    used_shot_ids: set[int] = set()
    used_sources_recent: list[str] = []
    photo_count = sum(1 for b in plan.beats if b.chosen_asset and b.chosen_asset.media_type == "photo")
    max_photos = max(1, int(round(len(plan.beats) * max_photo_share)))

    stats = {"matched_video": 0, "kept_photo": photo_count, "unmatched": 0}
    available = [s for s in catalog.shots if s.clean]

    for beat in plan.beats:
        # Respect already-approved archival photos only up to max_photo_share
        if beat.chosen_asset and beat.chosen_asset.qa_status == "approved":
            if beat.chosen_asset.media_type == "video":
                stats["matched_video"] += 1
                continue
            if beat.asset_intent == "archival_photo" and photo_count <= max_photos:
                continue

        # Decide if this beat really requires an archival photo
        keep_as_photo = (
            beat.asset_intent == "archival_photo"
            and beat.chosen_asset is not None
            and beat.chosen_asset.media_type == "photo"
            and photo_count <= max_photos
        )
        if keep_as_photo:
            continue

        beat_kw = _kw(" ".join([beat.narration, beat.section_title, *beat.entities, *beat.search_queries]))
        scored: list[tuple[float, PoolShot]] = []
        for shot in available:
            if shot.shot_id in used_shot_ids:
                continue
            if shot.duration_ms < max(2500, int(beat.duration_ms * 0.88)):
                continue
            shot_kw = _kw(" ".join([shot.description, shot.subtitle_text, shot.source_title, *shot.tags]))
            overlap = len(beat_kw & shot_kw)
            # Small diversity preference so consecutive beats vary sources/angles nicely
            recent_pen = 0.4 if shot.source_path in used_sources_recent[-1:] else 0.0
            dur_fit = 0.2 if shot.duration_ms >= beat.duration_ms else 0.0
            score = overlap + dur_fit - recent_pen
            scored.append((score, shot))

        if not scored:
            stats["unmatched"] += 1
            continue

        scored.sort(key=lambda item: -item[0])
        best_shot = scored[0][1]
        used_shot_ids.add(best_shot.shot_id)
        used_sources_recent.append(best_shot.source_path)

        alts = [
            AssetRef(
                path=alt_shot.source_path,
                media_type="video",
                source_start_ms=alt_shot.start_ms,
                source_end_ms=alt_shot.end_ms,
                source_url=alt_shot.source_url,
                licence="Core Pool Video",
                qa_status="pending",
                qa_reason=f"Pool S{alt_shot.shot_id}: {alt_shot.description[:60]}",
            )
            for _, alt_shot in scored[1:3]
        ]

        # If beat previously held a photo, drop count because we upgraded it to moving video B-roll
        if beat.chosen_asset and beat.chosen_asset.media_type == "photo":
            photo_count = max(0, photo_count - 1)
            stats["kept_photo"] = photo_count

        beat.asset_intent = "movie_clip"
        beat.chosen_asset = AssetRef(
            path=best_shot.source_path,
            media_type="video",
            source_start_ms=best_shot.start_ms,
            source_end_ms=best_shot.end_ms,
            source_url=best_shot.source_url,
            licence="Core Pool Video",
            qa_status="pending",
            qa_reason=f"Pool S{best_shot.shot_id}: {best_shot.description[:60]}",
        )
        beat.alternatives = alts
        stats["matched_video"] += 1

    return stats
