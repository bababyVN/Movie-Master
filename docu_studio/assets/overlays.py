"""Programmatic generation of documentary visual overlays and transition SFX."""
from __future__ import annotations

import math
import random
import shutil
import struct
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def ensure_vignette_png(path: str | Path, width: int = 1920, height: int = 1080, strength: float = 0.72) -> Path:
    """Create a smooth dark outer-edge vignette PNG with transparent center."""
    out = Path(path)
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    # Build at quarter resolution and upscale with bicubic for smoothness & speed
    sw, sh = max(64, width // 4), max(64, height // 4)
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    px = img.load()
    cx, cy = sw / 2.0, sh / 2.0
    max_r = math.hypot(cx, cy)
    for y in range(sh):
        dy = (y - cy) / cy
        for x in range(sw):
            dx = (x - cx) / cx
            # Elliptical distance so 16:9 corners darken evenly without squeezing center
            dist = math.hypot(dx, dy) / math.sqrt(2.0)
            t = max(0.0, min(1.0, (dist - 0.42) / 0.58))
            alpha = int(round(255 * strength * (t ** 2.1)))
            px[x, y] = (0, 0, 0, alpha)
    full = img.resize((width, height), Image.Resampling.BICUBIC)
    full.save(out, "PNG")
    return out


def ensure_watermark_png(path: str | Path, label: str = "DOCU", size: int = 128) -> Path:
    """Create a clean circular vintage film-badge watermark PNG."""
    out = Path(path)
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = 6
    draw.ellipse((pad, pad, size - pad, size - pad), fill=(18, 18, 22, 200), outline=(235, 190, 60, 235), width=5)
    draw.ellipse((pad + 9, pad + 9, size - pad - 9, size - pad - 9), outline=(235, 190, 60, 120), width=2)
    font = None
    for candidate in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(candidate).is_file():
            font = ImageFont.truetype(candidate, size // 4)
            break
    if font is None:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label[:5], font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((size - tw) / 2 - bbox[0], (size - th) / 2 - bbox[1]), label[:5], fill=(245, 205, 75, 245), font=font)
    img.save(out, "PNG")
    return out


def ensure_film_scratch_video(
    path: str | Path,
    width: int = 1920,
    height: int = 1080,
    duration_s: int = 10,
    fps: int = 24,
) -> Path:
    """Create a subtle looping vintage film-grain + vertical scratch overlay MP4 on black background.

    Intended to be layered on CapCut Video Track 2 with 'Screen' (滤色) blend mode and ~20-30% opacity.
    """
    out = Path(path)
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH; cannot generate film scratch overlay")

    tmp_dir = out.parent / f"._{out.stem}_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    total_frames = duration_s * fps
    # Generate 960x540 frames and let FFmpeg scale smoothly to 1080p
    fw, fh = width // 2, height // 2
    scratch_x = [int(fw * 0.19), int(fw * 0.78)]
    try:
        for i in range(total_frames):
            frame = Image.new("L", (fw, fh), 0)
            draw = ImageDraw.Draw(frame)
            # Subtle dust specks
            for _ in range(rng.randint(8, 22)):
                px = rng.randint(0, fw - 1)
                py = rng.randint(0, fh - 1)
                r = rng.choice((1, 1, 2))
                val = rng.randint(70, 165)
                draw.ellipse((px, py, px + r, py + r), fill=val)
            # Faint flickering vertical film scratches (like classic documentary overlays)
            for idx, base_x in enumerate(scratch_x):
                if rng.random() < (0.85 if idx == 0 else 0.45):
                    sx = base_x + rng.randint(-3, 3)
                    y0 = rng.randint(0, fh // 5)
                    y1 = fh - rng.randint(0, fh // 5)
                    val = rng.randint(55, 130)
                    draw.line((sx, y0, sx + rng.randint(-1, 1), y1), fill=val, width=1)
            frame = frame.filter(ImageFilter.GaussianBlur(radius=0.35))
            frame.save(tmp_dir / f"f_{i:04d}.png", "PNG")

        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "f_%04d.png"),
            "-vf", f"scale={width}:{height}:flags=bilinear,noise=alls=7:allf=t,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-movflags", "+faststart", str(out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg scratch overlay failed: {res.stderr[-300:]}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def ensure_whoosh_sfx(path: str | Path, duration_s: float = 0.55, sample_rate: int = 44100) -> Path:
    """Generate a soft low-passed transition whoosh WAV for section slides."""
    out = Path(path)
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_s * sample_rate)
    rng = random.Random(101)
    # Two-pole smoothing state for warm airy whoosh rather than harsh static
    lp1 = 0.0
    lp2 = 0.0
    pcm = bytearray()
    for i in range(n_samples):
        t = i / max(1, n_samples - 1)
        env = math.sin(math.pi * t) ** 1.7
        cutoff = 0.02 + 0.14 * math.sin(math.pi * t)
        white = rng.uniform(-1.0, 1.0)
        lp1 += cutoff * (white - lp1)
        lp2 += cutoff * (lp1 - lp2)
        val = max(-1.0, min(1.0, lp2 * env * 1.8))
        pcm += struct.pack("<h", int(val * 22000))
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return out


def ensure_default_pack(pack_dir: str | Path, watermark_label: str = "DOCU") -> dict[str, Path]:
    """Ensure all default packaging overlays & SFX exist in `pack_dir`."""
    root = Path(pack_dir)
    return {
        "vignette": ensure_vignette_png(root / "vignette_1080p.png"),
        "grain": ensure_film_scratch_video(root / "film_scratch_1080p.mp4"),
        "watermark": ensure_watermark_png(root / "watermark.png", label=watermark_label),
        "sfx": ensure_whoosh_sfx(root / "whoosh_transition.wav"),
    }
