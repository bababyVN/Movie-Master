"""Frame-exact clip rendering, verification, resume and master concat."""
from __future__ import annotations

import hashlib
import json
import os
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

from .media import find_tool, ffprobe_json, is_image, run_tool
from .timebase import format_seconds, fps_to_str, parse_fps
from .timeline import Timeline, TimelineClip, atomic_write_text

RENDER_VERSION = 1
_FONT_CANDIDATES = [Path("C:/Windows/Fonts/arial.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                    Path("/System/Library/Fonts/Helvetica.ttc")]


@dataclass(frozen=True)
class RenderSettings:
    fps: Fraction
    width: int = 1920
    height: int = 1080
    crf: int = 18
    preset: str = "medium"
    threads_per_job: int = 4
    bframes: int = 0

    def timescale(self) -> int:
        num = self.fps.numerator
        return num if num >= 1000 else num * 1000

    def key(self) -> dict:
        return {"fps": fps_to_str(self.fps), "w": self.width, "h": self.height, "crf": self.crf,
                "preset": self.preset, "bf": self.bframes, "v": RENDER_VERSION}


@dataclass
class VerifyResult:
    ok: bool
    frames: int | None
    problems: list[str] = field(default_factory=list)


def verify_clip(path: Path, expected_frames: int, settings: RenderSettings, decode: bool = True) -> VerifyResult:
    count_flag, count_key = ("-count_frames", "nb_read_frames") if decode else ("-count_packets", "nb_read_packets")
    try:
        data = ffprobe_json(path, count_flag, "-show_entries",
                            f"stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,start_time,{count_key}")
    except Exception as exc:  # noqa: BLE001 - any probe failure means the file is not usable
        return VerifyResult(False, None, [f"probe failed: {exc}"])
    streams = data.get("streams") or []
    problems: list[str] = []
    video = [s for s in streams if s.get("codec_type") == "video"]
    if len(video) != 1:
        return VerifyResult(False, None, [f"expected 1 video stream, found {len(video)}"])
    if len(streams) != 1:
        problems.append(f"unexpected extra streams: {[s.get('codec_type') for s in streams]}")
    v = video[0]
    frames = int(v.get(count_key) or 0)
    if frames != expected_frames:
        problems.append(f"frame count {frames} != expected {expected_frames}")
    if v.get("codec_name") != "h264":
        problems.append(f"codec {v.get('codec_name')}")
    if (int(v.get("width") or 0), int(v.get("height") or 0)) != (settings.width, settings.height):
        problems.append(f"resolution {v.get('width')}x{v.get('height')}")
    if v.get("pix_fmt") != "yuv420p":
        problems.append(f"pix_fmt {v.get('pix_fmt')}")
    try:
        if parse_fps(v.get("r_frame_rate", "0/1")) != settings.fps:
            problems.append(f"frame rate {v.get('r_frame_rate')}")
    except (ValueError, ZeroDivisionError):
        problems.append(f"frame rate {v.get('r_frame_rate')}")
    start = v.get("start_time")
    if start not in (None, "N/A") and abs(Fraction(start)) * settings.fps >= Fraction(1, 2):
        problems.append(f"start_time {start}")
    return VerifyResult(not problems, frames, problems)


def _video_filter(settings: RenderSettings, pad: bool, micro_zoom: bool = False,
                  frames: int = 0, zoom_in: bool = True) -> str:
    w, h = settings.width, settings.height
    fps = fps_to_str(settings.fps)
    chain = [
        "setpts=PTS-STARTPTS",
        f"fps={fps}",
        "scale=trunc(iw*sar/2)*2:ih",
        "setsar=1",
        f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos",
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black",
        "setsar=1",
    ]
    if micro_zoom and frames > 1:
        n = max(frames - 1, 1)
        z = f"1+0.04*on/{n}" if zoom_in else f"1.04-0.04*on/{n}"
        chain.extend([
            f"scale={2 * w}:{2 * h}:flags=bicubic",
            f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps={fps}",
            "setsar=1",
        ])
    chain.append("format=yuv420p")
    if pad:
        chain.append("tpad=stop=-1:stop_mode=clone")
    return ",".join(chain)


def _encode_args(settings: RenderSettings, frames: int) -> list[str]:
    return ["-frames:v", str(frames), "-c:v", "libx264", "-preset", settings.preset, "-crf", str(settings.crf),
            "-bf", str(settings.bframes), "-pix_fmt", "yuv420p", "-threads", str(settings.threads_per_job),
            "-fps_mode", "passthrough", "-video_track_timescale", str(settings.timescale()),
            "-an", "-sn", "-dn", "-map_metadata", "-1", "-movflags", "+faststart"]


def build_clip_command(src: str, start_ms: int, frames: int, out: Path, settings: RenderSettings,
                       accurate_seek: bool = False, pad: bool = False,
                       micro_zoom: bool = False, zoom_in: bool = True) -> list[str]:
    ss = format_seconds(Fraction(start_ms, 1000))
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y"]
    cmd += ["-i", src, "-ss", ss] if accurate_seek else ["-ss", ss, "-i", src]
    vf = _video_filter(settings, pad, micro_zoom=micro_zoom, frames=frames, zoom_in=zoom_in)
    cmd += ["-map", "0:v:0", "-vf", vf, *_encode_args(settings, frames), "-f", "mp4", str(out)]
    return cmd


PHOTO_ZOOM = 0.08  # slow Ken Burns zoom over the clip: 8 %


def build_photo_command(src: str, frames: int, out: Path, settings: RenderSettings, zoom_in: bool = True) -> list[str]:
    """Still photo -> clip with a slow centred zoom. Fit inside the frame (black bars like pillarboxed film),
    upscaled 2x before zoompan so the motion is smooth instead of stepping by whole pixels."""
    w, h = settings.width, settings.height
    fps = fps_to_str(settings.fps)
    n = max(frames - 1, 1)
    z = f"1+{PHOTO_ZOOM}*on/{n}" if zoom_in else f"{1 + PHOTO_ZOOM}-{PHOTO_ZOOM}*on/{n}"
    vf = ",".join([
        "format=rgb24",  # JPEGs decode as full-range yuvj; going through RGB gives normal tv-range yuv420p
        f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos",
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black",
        "setsar=1",
        f"scale={2 * w}:{2 * h}:flags=bicubic",
        f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps={fps}",
        "setsar=1",
        "scale=out_range=tv",
        "format=yuv420p",
        "setparams=range=tv",
    ])
    return [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-loop", "1",
            "-framerate", fps, "-i", src, "-vf", vf, *_encode_args(settings, frames), "-f", "mp4", str(out)]


def _filter_path(path: Path) -> str:
    return "'" + str(path).replace("\\", "/").replace(":", "\\:").replace("'", "") + "'"


def build_placeholder_command(clip: TimelineClip, out: Path, text_file: Path | None, settings: RenderSettings) -> list[str]:
    src = f"color=c=0x1e1e28:s={settings.width}x{settings.height}:r={fps_to_str(settings.fps)}"
    vf = "format=yuv420p"
    font = next((f for f in _FONT_CANDIDATES if f.exists()), None)
    if text_file is not None and font is not None:
        vf = (f"drawtext=fontfile={_filter_path(font)}:textfile={_filter_path(text_file)}:fontcolor=white:"
              f"fontsize={max(18, settings.height // 30)}:line_spacing=8:x=(w-text_w)/2:y=(h-text_h)/2,format=yuv420p")
    return [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src,
            "-vf", vf, *_encode_args(settings, clip.frames), "-f", "mp4", str(out)]


def placeholder_text(clip: TimelineClip) -> str:
    body = textwrap.fill(clip.narration[:300], 60) if clip.narration else ""
    return f"#{clip.clip_id}  MISSING FOOTAGE  ({clip.chapter})\n\n{body}"


def clip_hash(clip: TimelineClip, settings: RenderSettings) -> str:
    payload = {"src": clip.source_path, "ss": clip.source_start_ms, "frames": clip.frames, "status": clip.status,
               "text": clip.narration if clip.status != "assigned" else "", **settings.key()}
    if clip.micro_zoom:
        payload["mz"] = True
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class ClipOutcome:
    filename: str
    status: str  # ok | padded | failed
    attempt: str = ""
    frames: int | None = None
    errors: list[str] = field(default_factory=list)
    seconds: float = 0.0


def render_one(clip: TimelineClip, clips_dir: Path, settings: RenderSettings) -> ClipOutcome:
    out = clips_dir / clip.filename
    tmp = clips_dir / (clip.filename[:-4] + ".part.mp4")
    started = time.perf_counter()
    errors: list[str] = []
    if clip.status == "assigned" and clip.source_path and is_image(clip.source_path):
        attempts = [("photo", {})]
        builder = lambda kw: build_photo_command(clip.source_path, clip.frames, tmp, settings,  # noqa: E731
                                                 zoom_in=clip.clip_id % 2 == 1)
    elif clip.status == "assigned" and clip.source_path:
        if clip.micro_zoom:
            zi = clip.clip_id % 2 == 1
            attempts = [("fast_seek_mz", dict(accurate_seek=False, pad=False, micro_zoom=True, zoom_in=zi)),
                        ("accurate_seek_mz", dict(accurate_seek=True, pad=False, micro_zoom=True, zoom_in=zi)),
                        ("accurate_seek", dict(accurate_seek=True, pad=False, micro_zoom=False)),
                        ("pad_last_frame", dict(accurate_seek=True, pad=True, micro_zoom=False))]
        else:
            attempts = [("fast_seek", dict(accurate_seek=False, pad=False)),
                        ("accurate_seek", dict(accurate_seek=True, pad=False)),
                        ("pad_last_frame", dict(accurate_seek=True, pad=True))]
        builder = lambda kw: build_clip_command(clip.source_path, clip.source_start_ms or 0, clip.frames, tmp, settings, **kw)  # noqa: E731
    else:
        text_file = clips_dir / (clip.filename[:-4] + ".placeholder.txt")
        text_file.write_text(placeholder_text(clip), encoding="utf-8")
        attempts = [("placeholder", dict(text=True)), ("placeholder_plain", dict(text=False))]
        builder = lambda kw: build_placeholder_command(clip, tmp, text_file if kw["text"] else None, settings)  # noqa: E731

    try:
        for name, kw in attempts:
            result = run_tool(builder(kw))
            if result.returncode != 0:
                errors.append(f"{name}: ffmpeg exit {result.returncode}: {result.stderr.strip()[-300:]}")
                continue
            check = verify_clip(tmp, clip.frames, settings)
            if check.ok:
                _retry_windows_lock(lambda: os.replace(tmp, out))
                status = "padded" if kw.get("pad") else "ok"
                return ClipOutcome(clip.filename, status, name, check.frames, errors, time.perf_counter() - started)
            errors.append(f"{name}: {'; '.join(check.problems)}")
        return ClipOutcome(clip.filename, "failed", "", None, errors, time.perf_counter() - started)
    finally:
        _remove_quietly(tmp)
        if clip.status != "assigned":
            _remove_quietly(clips_dir / (clip.filename[:-4] + ".placeholder.txt"))


def _retry_windows_lock(action, attempts: int = 20, wait_s: float = 0.25):
    """Windows: a virus scanner or indexer may hold a fresh file for a moment; wait instead of failing."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(2.0, wait_s * (1.25 ** attempt)))


def _remove_quietly(path: Path) -> None:
    try:
        _retry_windows_lock(lambda: path.unlink(missing_ok=True))
    except OSError:
        pass  # a leftover temp file is harmless: it is cleaned at the start of the next render


def render_timeline(timeline: Timeline, out_dir: Path, settings: RenderSettings, workers: int = 6,
                    only: set[int] | None = None, progress: Callable[[str], None] = print) -> dict:
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for stale in clips_dir.glob("*.part.mp4"):
        _remove_quietly(stale)
    state_path = out_dir / "render_state.json"
    state: dict = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    lock = threading.Lock()

    todo: list[TimelineClip] = []
    for clip in timeline.clips:
        if only is not None and clip.clip_id not in only:
            continue
        entry = state.get(clip.filename)
        if entry and entry.get("hash") == clip_hash(clip, settings) and entry.get("status") in ("ok", "padded") \
                and (clips_dir / clip.filename).exists():
            clip.render_status = entry["status"]
            continue
        todo.append(clip)

    progress(f"render: {len(todo)} clips to render, {len(timeline.clips) - len(todo)} already done")
    started = time.perf_counter()
    done = 0
    executor = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = {executor.submit(render_one, clip, clips_dir, settings): clip for clip in todo}
        for future in as_completed(futures):
            clip = futures[future]
            try:
                outcome = future.result()
            except OSError as exc:  # e.g. a file locked by CapCut / a virus scanner: retry on the next run
                outcome = ClipOutcome(clip.filename, "failed", "", None, [f"{type(exc).__name__}: {exc}"])
            clip.render_status = outcome.status
            with lock:
                state[clip.filename] = {"hash": clip_hash(clip, settings), "status": outcome.status,
                                        "attempt": outcome.attempt, "frames": outcome.frames,
                                        "errors": outcome.errors, "seconds": round(outcome.seconds, 2)}
                done += 1
                if done % 25 == 0 or done == len(todo):
                    atomic_write_text(state_path, json.dumps(state, indent=1))
                    elapsed = time.perf_counter() - started
                    progress(f"render: {done}/{len(todo)} ({elapsed:.0f}s elapsed)")
                if outcome.status == "failed":
                    progress(f"render: FAILED {clip.filename}: {outcome.errors[-1] if outcome.errors else ''}")
    except KeyboardInterrupt:
        executor.shutdown(wait=False, cancel_futures=True)
        atomic_write_text(state_path, json.dumps(state, indent=1))
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    atomic_write_text(state_path, json.dumps(state, indent=1))

    statuses = [c.render_status for c in timeline.clips]
    return {
        "clips_total": len(timeline.clips),
        "rendered_this_run": len(todo),
        "ok": statuses.count("ok"),
        "padded": statuses.count("padded"),
        "failed": statuses.count("failed"),
        "pending": statuses.count("pending"),
        "placeholders": sum(1 for c in timeline.clips if c.status != "assigned"),
        "render_seconds": round(time.perf_counter() - started, 1),
        "failed_clips": [c.filename for c in timeline.clips if c.render_status == "failed"],
        "padded_clips": [c.filename for c in timeline.clips if c.render_status == "padded"],
    }


def concat_master(timeline: Timeline, out_dir: Path, settings: RenderSettings) -> dict:
    clips_dir = out_dir / "clips"
    list_path = out_dir / "master_concat.txt"
    lines = []
    for clip in timeline.clips:
        path = (clips_dir / clip.filename).resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{path}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    master = out_dir / "master_video.mp4"
    tmp = out_dir / "master_video.part.mp4"
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
           "-i", str(list_path), "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
    result = run_tool(cmd)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return {"ok": False, "error": result.stderr.strip()[-500:]}
    check = verify_clip(tmp, timeline.total_frames, settings, decode=False)
    _retry_windows_lock(lambda: os.replace(tmp, master))
    list_path.unlink(missing_ok=True)
    return {"ok": check.ok, "frames": check.frames, "expected_frames": timeline.total_frames,
            "problems": check.problems}


def mux_voice(video_path: Path, voice_path: Path, out_path: Path) -> Path:
    """Mux an audio/voice track onto ``video_path`` (stream-copy video, AAC audio, -shortest)."""
    video_path = Path(video_path)
    voice_path = Path(voice_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part.mp4")
    cmd = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(video_path), "-i", str(voice_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", "-f", "mp4", str(tmp),
    ]
    try:
        result = run_tool(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg voice mux failed: {result.stderr.strip()[-400:]}")
        _retry_windows_lock(lambda: os.replace(tmp, out_path))
    finally:
        _remove_quietly(tmp)
    return out_path
