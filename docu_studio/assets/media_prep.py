"""Media preprocessing: perceptual hashing for deduplication and FFmpeg black-bar removal."""
from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def compute_phash(image_path: str | Path) -> int | None:
    """Compute a 64-bit DCT-like perceptual hash for image deduplication."""
    p = Path(image_path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            gray = im.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32)
    except Exception:
        return None
    # 2D DCT via separable 1D cosine transform matrix (no scipy dependency required)
    n = 32
    k = np.arange(8)[:, None]
    x = np.arange(n)[None, :]
    basis = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    dct = (basis @ arr @ basis.T).flatten()[1:65]  # skip DC term
    med = float(np.median(dct))
    bits = 0
    for b in (dct > med):
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def probe_video_info(video_path: str | Path) -> tuple[int, int, int]:
    """Return (width, height, duration_ms) via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0, 0, 0
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "csv=p=0:s=,", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return 0, 0, 0
    w = h = dur_ms = 0
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(parts) >= 2 and not w:
            try:
                w, h = int(parts[0]), int(parts[1])
            except ValueError:
                pass
        if len(parts) == 1 and not dur_ms:
            try:
                dur_ms = int(float(parts[0]) * 1000)
            except ValueError:
                pass
        elif len(parts) >= 3 and not dur_ms:
            try:
                dur_ms = int(float(parts[2]) * 1000)
            except ValueError:
                pass
    return w, h, dur_ms


def detect_black_bars(video_path: str | Path) -> tuple[int, int, int, int] | None:
    """Detect hardcoded letterbox/pillarbox bars across 3 sample timestamps.

    Returns (crop_w, crop_h, crop_x, crop_y) only if bars remove >4% of width or height, else None.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    w, h, dur_ms = probe_video_info(video_path)
    if w <= 0 or h <= 0 or dur_ms <= 0:
        return None

    crops: list[tuple[int, int, int, int]] = []
    for frac in (0.20, 0.50, 0.80):
        t_s = max(0.2, (dur_ms / 1000.0) * frac)
        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-ss", f"{t_s:.2f}", "-i", str(video_path),
            "-vframes", "8", "-vf", "cropdetect=24:16:0", "-f", "null", "-",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            continue
        matches = _CROP_RE.findall(res.stderr)
        if matches:
            cw, ch, cx, cy = (int(v) for v in matches[-1])
            if cw >= w * 0.45 and ch >= h * 0.45:
                crops.append((cw, ch, cx, cy))
    if not crops:
        return None
    cw, ch, cx, cy = Counter(crops).most_common(1)[0][0]
    if cw <= w * 0.96 or ch <= h * 0.96:
        return cw, ch, cx, cy
    return None


def crop_black_bars_if_needed(video_path: str | Path, out_dir: Path | None = None) -> tuple[Path, bool]:
    """Strip hardcoded black bars if >4% margins are detected so CapCut blur-pillars work properly."""
    src = Path(video_path)
    crop = detect_black_bars(src)
    if crop is None:
        return src, False
    cw, ch, cx, cy = crop
    dest_dir = out_dir or src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    clean = dest_dir / f"{src.stem}_clean.mp4"
    if clean.is_file():
        return clean, True
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return src, False
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(src),
        "-vf", f"crop={cw}:{ch}:{cx}:{cy},setsar=1",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clean),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired:
        clean.unlink(missing_ok=True)
        return src, False
    if res.returncode == 0 and clean.is_file():
        return clean, True
    clean.unlink(missing_ok=True)
    return src, False
