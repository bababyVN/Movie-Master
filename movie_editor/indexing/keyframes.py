"""Keyframe selection from the in-memory per-shot samples, and JPEG writing.

Targets: 1 keyframe (middle) for shots < 1 s; otherwise 3 at 20/50/80 % plus one more per full 6 s
beyond the first 6 s, spread evenly between 20 % and 80 % (capped at MAX_KEYFRAMES). Each target picks
the nearest buffered sample (samples are taken every ~0.5 s, so the error is <= 0.25 s); duplicates
collapse.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

JPEG_QUALITY = 85
MAX_KEYFRAMES = 24


def keyframe_targets(start_ms: int, end_ms: int) -> list[int]:
    dur = end_ms - start_ms
    if dur < 1000:
        return [start_ms + dur // 2]
    n = min(MAX_KEYFRAMES, 3 + max(0, dur - 6000) // 6000)
    return [int(start_ms + dur * (0.2 + 0.6 * i / (n - 1))) for i in range(n)]


def pick_samples(sample_times: list[int], targets: list[int]) -> list[int]:
    """Indices into sample_times nearest to each target (deduplicated, ordered)."""
    if not sample_times:
        return []
    arr = np.asarray(sample_times)
    picks = sorted({int(np.abs(arr - t).argmin()) for t in targets})
    return picks


def write_jpeg(path: Path, frame_bgr: np.ndarray, quality: int = JPEG_QUALITY) -> None:
    ok, data = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"JPEG encode failed for {path}")
    path.write_bytes(data.tobytes())  # imwrite cannot handle non-ASCII paths on Windows
