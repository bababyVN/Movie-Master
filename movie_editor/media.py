"""ffmpeg / ffprobe helpers."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .timebase import parse_fps, round_half_up

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".m4v", ".webm", ".mpg", ".mpeg", ".wmv", ".ts", ".flv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


class MediaToolError(RuntimeError):
    pass


def find_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaToolError(f"{name} not found on PATH. Install FFmpeg and add its bin folder to PATH.")
    return path


def run_tool(args: list[str], cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd)


def ffprobe_json(path: str | Path, *args: str) -> dict:
    cmd = [find_tool("ffprobe"), "-v", "error", *args, "-of", "json", str(path)]
    result = run_tool(cmd)
    if result.returncode != 0:
        raise MediaToolError(f"ffprobe failed for {path}: {result.stderr.strip()[:500]}")
    return json.loads(result.stdout or "{}")


@dataclass(frozen=True)
class SourceInfo:
    path: Path
    duration_ms: int
    width: int
    height: int
    fps: Fraction | None


def probe_source(path: str | Path) -> SourceInfo:
    data = ffprobe_json(path, "-select_streams", "v:0", "-show_entries",
                        "format=duration:stream=width,height,avg_frame_rate,r_frame_rate,duration")
    streams = data.get("streams") or []
    if not streams:
        raise MediaToolError(f"no video stream in {path}")
    stream = streams[0]
    duration = (data.get("format") or {}).get("duration") or stream.get("duration")
    if not duration or duration == "N/A":
        raise MediaToolError(f"unknown duration for {path}")
    fps = None
    for key in ("avg_frame_rate", "r_frame_rate"):
        value = stream.get(key)
        if value and not value.startswith("0/") and value != "0/0":
            try:
                fps = parse_fps(value)
                break
            except (ValueError, ZeroDivisionError):
                pass
    return SourceInfo(Path(path), round_half_up(Fraction(duration) * 1000),
                      int(stream.get("width") or 0), int(stream.get("height") or 0), fps)


def probe_audio_seconds(path: str | Path) -> tuple[Fraction, bool]:
    """Return (duration, exact). Exact when the stream reports a sample-accurate duration_ts."""
    data = ffprobe_json(path, "-select_streams", "a:0", "-show_entries",
                        "stream=codec_name,duration_ts,time_base,duration:format=duration")
    streams = data.get("streams") or []
    if not streams:
        raise MediaToolError(f"no audio stream in {path}")
    stream = streams[0]
    if stream.get("duration_ts") and stream.get("time_base") and str(stream.get("codec_name", "")).startswith("pcm"):
        return Fraction(int(stream["duration_ts"])) * Fraction(stream["time_base"]), True
    duration = stream.get("duration") or (data.get("format") or {}).get("duration")
    if not duration or duration == "N/A":
        raise MediaToolError(f"unknown audio duration for {path}")
    return Fraction(duration), False


def collect_sources(paths: list[str | Path], images: bool = True) -> list[Path]:
    """Video files (and photos, unless images=False) under the given folders/files."""
    wanted = VIDEO_EXTENSIONS | (IMAGE_EXTENSIONS if images else set())
    found: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            found.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in wanted and f.is_file()))
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"source not found: {p}")
    return found
