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


def _overlay_coords(pos: str) -> tuple[str, str]:
    key = (pos or "right").lower()
    if key == "left":
        return "W*0.06", "(H-h)*0.38"
    if key == "center":
        return "(W-w)/2", "(H-h)*0.38"
    if key == "left-low":
        return "W*0.08", "(H-h)*0.45"
    if key == "right-low":
        return "W-w-W*0.08", "(H-h)*0.45"
    return "W-w-W*0.06", "(H-h)*0.38"


def _normalize_overlays(overlay_path: str | None, overlay_start_ms: int,
                        overlay_end_ms: int | None, overlay_pos: str,
                        overlays: list[dict] | None) -> list[dict]:
    items: list[dict] = []
    if overlays:
        for item in overlays:
            p = str(item.get("path") or "")
            if p and Path(p).is_file():
                items.append({
                    "path": p,
                    "start_ms": int(item.get("start_ms", 0)),
                    "end_ms": item.get("end_ms"),
                    "pos": str(item.get("pos") or "right"),
                    "scale": float(item.get("scale") or 0.40),
                    "fade_in": bool(item.get("fade_in", True)),
                    "fade_out": bool(item.get("fade_out", True)),
                })
    elif overlay_path and Path(overlay_path).is_file():
        items.append({
            "path": str(overlay_path),
            "start_ms": int(overlay_start_ms),
            "end_ms": overlay_end_ms,
            "pos": str(overlay_pos or "right"),
            "scale": 0.40,
            "fade_in": True,
            "fade_out": True,
        })
    return items


def attach_master_overlays(timeline: Timeline, master_overlays: list[dict], min_slice_ms: int = 80) -> int:
    """Distribute master-timeline [start_ms, end_ms] overlays across overlapping clips seamlessly.

    Slices crossing a clip boundary disable fade-out on the outgoing tail and fade-in on the incoming head
    so the graphic persists continuously across cuts while preserving parallel per-clip rendering.
    """
    attached = 0
    for clip in timeline.clips:
        clip.overlays = []
        clip.overlay_path = ""
        clip.overlay_start_ms = 0
        clip.overlay_end_ms = 0
    for ov in master_overlays:
        path = str(ov.get("path") or "")
        if not path or not Path(path).is_file():
            continue
        abs_s = int(ov.get("start_ms", 0))
        abs_e = int(ov["end_ms"]) if ov.get("end_ms") is not None else abs_s + 2500
        pos = str(ov.get("pos") or "right")
        scale = float(ov.get("scale") or 0.24)
        for clip in timeline.clips:
            c0 = int(round(clip.start_frame * 1000 / float(timeline.fps)))
            c1 = int(round(clip.end_frame * 1000 / float(timeline.fps)))
            s = max(abs_s, c0)
            e = min(abs_e, c1)
            if e - s < min_slice_ms:
                continue
            entry = {
                "path": path,
                "start_ms": s - c0,
                "end_ms": e - c0,
                "pos": pos,
                "scale": scale,
                "fade_in": (s == abs_s),
                "fade_out": (e == abs_e),
            }
            clip.overlays.append(entry)
            if not clip.overlay_path:
                clip.overlay_path = path
                clip.overlay_start_ms = entry["start_ms"]
                clip.overlay_end_ms = entry["end_ms"]
                clip.overlay_pos = pos
            attached += 1
    return attached


def _overlay_filter_graph(base_expr: str, ov_items: list[dict], w: int, h: int, fps: str,
                          total_dur: float | None = None, post_chain: str = "") -> tuple[list[str], str]:
    """Build filter_complex stages and input args for framed overlays (+ optional post_chain like ass=)."""
    dims_enables: list[str] = []
    windows: list[tuple[float, float]] = []
    for ov in ov_items:
        t0 = max(0.0, ov["start_ms"] / 1000.0)
        raw_end = int(ov["end_ms"]) / 1000.0 if ov.get("end_ms") is not None else (total_dur or (t0 + 3.0))
        t1 = min(total_dur, raw_end) if total_dur is not None else raw_end
        if t1 <= t0:
            t0, t1 = 0.0, (total_dur if total_dur is not None else t0 + 3.0)
        windows.append((t0, t1))
        dims_enables.append(f"between(t,{t0:.3f},{t1:.3f})")
    enable_any = "+".join(dims_enables)
    sep = "" if base_expr.endswith("]") else ","
    fc_parts = [f"{base_expr}{sep}eq=brightness=-0.05:saturation=0.88:enable='{enable_any}'[bg0]"]
    in_args: list[str] = []
    for idx, (ov, (t0, t1)) in enumerate(zip(ov_items, windows), 1):
        sc = min(0.75, max(0.15, float(ov.get("scale", 0.40))))
        max_ow = int(w * sc)
        max_oh = int(h * min(0.72, sc + 0.24))
        ox, oy = _overlay_coords(ov["pos"])
        fade_in = f",fade=t=in:st={t0:.3f}:d=0.14:alpha=1" if ov.get("fade_in", True) else ""
        want_out = ov.get("fade_out", True) and (total_dur is None or t1 < total_dur - 0.12)
        fade_out = f",fade=t=out:st={max(t0, t1 - 0.14):.3f}:d=0.14:alpha=1" if want_out else ""
        fc_parts.append(
            f"[{idx}:v]format=rgba,"
            f"scale={max_ow}:{max_oh}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad=iw+16:ih+16:8:8:color=0xf2efe6,"
            f"pad=iw+10:ih+10:5:5:color=0x101018@0.72"
            f"{fade_in}{fade_out}[ov{idx}]"
        )
        out_lbl = "bg_final" if idx == len(ov_items) else f"bg{idx}"
        fc_parts.append(
            f"[bg{idx - 1}][ov{idx}]overlay=x='{ox}':y='{oy}':"
            f"enable='between(t,{t0:.3f},{t1:.3f})':eof_action=pass:format=auto[{out_lbl}]"
        )
        in_args.extend(["-loop", "1", "-framerate", fps, "-t", f"{t1 + 0.05:.3f}", "-i", ov["path"]])
    fc_parts.append(f"[bg_final]{post_chain + ',' if post_chain else ''}scale=out_range=tv,format=yuv420p,setparams=range=tv[out]")
    return in_args, ";".join(fc_parts)


def _append_vf_and_encode(
    cmd: list[str],
    vf: str,
    frames: int,
    out: Path,
    settings: RenderSettings,
    overlay_path: str | None = None,
    overlay_start_ms: int = 0,
    overlay_end_ms: int | None = None,
    overlay_pos: str = "right",
    overlays: list[dict] | None = None,
) -> list[str]:
    """Append video filter / overlay graph + x264 encode flags shared by film & photo clips."""
    ov_items = _normalize_overlays(overlay_path, overlay_start_ms, overlay_end_ms, overlay_pos, overlays)
    if ov_items:
        w, h = settings.width, settings.height
        fps = fps_to_str(settings.fps)
        clip_dur = float(Fraction(frames) / settings.fps)
        in_args, fc = _overlay_filter_graph(f"[0:v]{vf}", ov_items, w, h, fps, total_dur=clip_dur)
        return [*cmd, *in_args, "-filter_complex", fc, "-map", "[out]",
                *_encode_args(settings, frames), "-f", "mp4", str(out)]
    return [*cmd, "-map", "0:v:0", "-vf", vf, *_encode_args(settings, frames), "-f", "mp4", str(out)]


def build_clip_command(src: str, start_ms: int, frames: int, out: Path, settings: RenderSettings,
                       accurate_seek: bool = False, pad: bool = False,
                       micro_zoom: bool = False, zoom_in: bool = True,
                       overlay_path: str | None = None, overlay_start_ms: int = 0,
                       overlay_end_ms: int | None = None, overlay_pos: str = "right",
                       overlays: list[dict] | None = None) -> list[str]:
    ss = format_seconds(Fraction(start_ms, 1000))
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y"]
    cmd += ["-i", src, "-ss", ss] if accurate_seek else ["-ss", ss, "-i", src]
    vf = _video_filter(settings, pad, micro_zoom=micro_zoom, frames=frames, zoom_in=zoom_in)
    return _append_vf_and_encode(
        cmd, vf, frames, out, settings,
        overlay_path=overlay_path, overlay_start_ms=overlay_start_ms,
        overlay_end_ms=overlay_end_ms, overlay_pos=overlay_pos, overlays=overlays,
    )


PHOTO_ZOOM = 0.08  # slow Ken Burns zoom over the clip: 8 %


def build_photo_command(src: str, frames: int, out: Path, settings: RenderSettings, zoom_in: bool = True,
                        overlay_path: str | None = None, overlay_start_ms: int = 0,
                        overlay_end_ms: int | None = None, overlay_pos: str = "right",
                        overlays: list[dict] | None = None) -> list[str]:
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
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-loop", "1",
           "-framerate", fps, "-i", src]
    return _append_vf_and_encode(
        cmd, vf, frames, out, settings,
        overlay_path=overlay_path, overlay_start_ms=overlay_start_ms,
        overlay_end_ms=overlay_end_ms, overlay_pos=overlay_pos, overlays=overlays,
    )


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
    if clip.overlay_path:
        payload.update(ov=clip.overlay_path, ov0=clip.overlay_start_ms,
                       ov1=clip.overlay_end_ms, ovp=clip.overlay_pos)
    if clip.overlays:
        payload["ovs"] = clip.overlays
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
        builder = lambda kw: build_photo_command(  # noqa: E731
            clip.source_path, clip.frames, tmp, settings, zoom_in=clip.clip_id % 2 == 1,
            overlay_path=clip.overlay_path, overlay_start_ms=clip.overlay_start_ms,
            overlay_end_ms=clip.overlay_end_ms, overlay_pos=clip.overlay_pos,
            overlays=clip.overlays,
        )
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
        builder = lambda kw: build_clip_command(  # noqa: E731
            clip.source_path, clip.source_start_ms or 0, clip.frames, tmp, settings,
            overlay_path=clip.overlay_path, overlay_start_ms=clip.overlay_start_ms,
            overlay_end_ms=clip.overlay_end_ms, overlay_pos=clip.overlay_pos,
            overlays=clip.overlays, **kw,
        )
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


def _fmt_ass_time(ms: int) -> str:
    cs = max(0, round(ms / 10))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs_rem = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs_rem:02d}"


def write_styled_ass(srt_path: Path, ass_path: Path, width: int = 1920, height: int = 1080) -> Path:
    """Convert a UTF-8 SRT subtitle file into a clean styled ASS file for crisp documentary burn-in."""
    from .srt import load_srt

    doc = load_srt(srt_path)
    font_size = max(24, round(height * 0.048))
    outline = max(2, round(height / 360))
    margin_v = max(24, round(height * 0.055))
    margin_h = max(30, round(width * 0.06))
    header = "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,Arial,{font_size},&H00FFFFFF,&H000000FF,&H32000000,&H96000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},1.5,2,{margin_h},{margin_h},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])
    lines = [header]
    for cue in doc.valid_cues:
        text = cue.text.replace("\r\n", "\n").replace("\n", r"\N").replace("{", r"\{").replace("}", r"\}")
        lines.append(f"Dialogue: 0,{_fmt_ass_time(cue.start_ms)},{_fmt_ass_time(cue.end_ms)},Default,,0,0,0,,{text}")
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return ass_path


def burn_subtitles(video_path: Path, sub_path: Path, out_path: Path,
                   width: int = 1920, height: int = 1080,
                   crf: int = 18, preset: str = "medium",
                   master_overlays: list[dict] | None = None,
                   fps: Fraction | str = Fraction(24)) -> Path:
    """Burn .srt or .ass subtitles (UTF-8, Vietnamese supported) + optional master-track overlays into ``video_path``."""
    video_path, sub_path, out_path = Path(video_path), Path(sub_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ass_tmp = None
    if sub_path.suffix.lower() == ".srt":
        ass_tmp = out_path.with_suffix(".subs.ass")
        write_styled_ass(sub_path, ass_tmp, width=width, height=height)
        vf = f"ass={_filter_path(ass_tmp)}"
    else:
        vf = f"ass={_filter_path(sub_path)}"
    tmp = out_path.with_name(out_path.name + ".part.mp4")
    ov_items = _normalize_overlays(None, 0, None, "right", master_overlays)
    fps_s = fps_to_str(fps) if isinstance(fps, Fraction) else str(fps)
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(video_path)]
    if ov_items:
        in_args, fc = _overlay_filter_graph("[0:v]", ov_items, width, height, fps_s, post_chain=vf)
        cmd += [*in_args, "-filter_complex", fc, "-map", "[out]", "-map", "0:a?"]
    else:
        cmd += ["-vf", vf]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart", "-f", "mp4", str(tmp)]
    try:
        result = run_tool(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg subtitle burn-in failed: {result.stderr.strip()[-400:]}")
        _retry_windows_lock(lambda: os.replace(tmp, out_path))
    finally:
        _remove_quietly(tmp)
        if ass_tmp is not None:
            _remove_quietly(ass_tmp)
    return out_path
