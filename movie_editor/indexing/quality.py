"""Per-shot quality heuristics.

Metrics are computed on the ~2 fps in-memory samples (384 px wide BGR) and on per-frame stats:

- black   : >= 80 % of the shot's frames are black (mean luma < 20 and luma std < 12 on 0..255).
- dark    : median sample luma < 28 (and not black).
- blurry  : median Laplacian variance of the grey sample < BLUR_VAR. Samples are always 384 px wide so
            the value is resolution-normalised by construction.
- short   : duration < 1.5 s.
- static  : mean per-frame motion (mean abs luma diff, 0..255) < STATIC_MOTION.
- credits : text-like samples (dark background, strong-edge density and a small fraction of bright
            pixels, i.e. bright glyphs on a dark card), measured on the frame minus black bars and minus
            the bottom quarter (burned-in subtitles). Flag when >= 50 % of samples are text-like and the
            shot lies in the first/last 4 % of the film with motion < 3, or anywhere when >= 80 % are text on a
            near-black card (>= 70 % pixels < 40) and the shot is static.

quality (0..1) starts at 1 and is multiplied by a penalty per flag plus a mild sharpness term.
motion is the raw mean abs luma frame difference (0..255 scale) — higher is more movement.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BLUR_VAR = 40.0
STATIC_MOTION = 0.6
DARK_LUMA = 28.0
SHORT_MS = 1500
EDGE_ZONE = 0.04

PENALTY = {"black": 0.0, "credits": 0.15, "dark": 0.5, "blurry": 0.6, "short": 0.7, "static": 0.9}


@dataclass
class SampleMetrics:
    luma: float
    lap_var: float
    edge_density: float
    bright_frac: float
    text_like: bool
    card_like: bool  # text-like on a mostly near-black card


def crop_borders(gray: np.ndarray, thr: float = 14.0) -> np.ndarray:
    """Remove letterbox/pillarbox bars (rows/cols whose mean luma < thr)."""
    rows = np.flatnonzero(gray.mean(axis=1) >= thr)
    cols = np.flatnonzero(gray.mean(axis=0) >= thr)
    if rows.size < gray.shape[0] // 4 or cols.size < gray.shape[1] // 4:
        return gray
    return gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def sample_metrics(frame_bgr: np.ndarray) -> SampleMetrics:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    luma = float(gray.mean())
    content = crop_borders(gray)
    lap_var = float(cv2.Laplacian(content, cv2.CV_32F).var())
    # text test ignores the bottom quarter, where burned-in subtitles live
    top = content[: max(8, content.shape[0] * 3 // 4)]
    edges = cv2.Canny(top, 100, 200)
    edge_density = float(np.count_nonzero(edges)) / edges.size
    bright_frac = float(np.count_nonzero(top > 170)) / top.size
    median = float(np.median(top[::4, ::4]))
    text_like = median < 70 and 0.03 < edge_density < 0.30 and 0.003 < bright_frac < 0.25
    card_like = text_like and float(np.count_nonzero(top < 40)) / top.size >= 0.7
    return SampleMetrics(luma, lap_var, edge_density, bright_frac, text_like, card_like)


def shot_flags(*, start_ms: int, end_ms: int, film_ms: int, black_frac: float, motion: float,
               samples: list[SampleMetrics]) -> tuple[set[str], float]:
    flags: set[str] = set()
    dur = end_ms - start_ms
    lumas = [m.luma for m in samples] or [0.0]
    laps = [m.lap_var for m in samples] or [0.0]
    luma = float(np.median(lumas))
    lap = float(np.median(laps))
    if black_frac >= 0.8:
        flags.add("black")
    elif luma < DARK_LUMA:
        flags.add("dark")
    if "black" not in flags and lap < BLUR_VAR:
        flags.add("blurry")
    if dur < SHORT_MS:
        flags.add("short")
    if motion < STATIC_MOTION:
        flags.add("static")
    if samples and "black" not in flags:
        text_frac = sum(m.text_like for m in samples) / len(samples)
        mid = (start_ms + end_ms) / 2
        in_zone = film_ms > 0 and (mid < film_ms * EDGE_ZONE or mid > film_ms * (1 - EDGE_ZONE))
        card_frac = sum(m.card_like for m in samples) / len(samples)
        if (in_zone and text_frac >= 0.5 and motion < 3.0) or (card_frac >= 0.8 and motion < STATIC_MOTION):
            flags.add("credits")
    q = 1.0
    for f in flags:
        q *= PENALTY.get(f, 1.0)
    q *= 0.7 + 0.3 * min(1.0, lap / (4 * BLUR_VAR))
    return flags, round(q, 4)
