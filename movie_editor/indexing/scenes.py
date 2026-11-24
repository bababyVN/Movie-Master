"""Scene grouping of consecutive shots.

Each shot gets a colour signature from its keyframes: a joint H×S histogram (8×4 bins) and a V histogram
(16 bins), both L1-normalised and averaged over the keyframes. Similarity of two shots is
min(intersection(HS), intersection(V)), so greyscale material is compared on luminance only (its HS
histograms all collapse into the S=0 bins and never disagree) while colour material must match on both.

Shot i continues the current scene when its similarity with ANY of the previous WINDOW shots is
>= SIM_THRESHOLD (A/B/A dialogue cutting stays together) and neither it nor the previous shot is black
(fades to black separate scenes). Otherwise a new scene starts. scene_group is 0-based per film.
Tuned by eye on the M2 benchmark films (62 min B&W: 47 scenes / 345 shots); it is a coarse heuristic.
"""
from __future__ import annotations

import cv2
import numpy as np

WINDOW = 4
SIM_THRESHOLD = 0.8  # 0.6-0.75 merged most of a B&W film into a few scenes
_HS_BINS = 32


def colour_signature(frames_bgr: list[np.ndarray]) -> np.ndarray:
    sigs = []
    for f in frames_bgr:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        hs = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel()
        v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).ravel()
        sigs.append(np.concatenate([hs / max(hs.sum(), 1.0), v / max(v.sum(), 1.0)]))
    return np.mean(sigs, axis=0) if sigs else np.zeros(_HS_BINS + 16, np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    hs = float(np.minimum(a[:_HS_BINS], b[:_HS_BINS]).sum())
    v = float(np.minimum(a[_HS_BINS:], b[_HS_BINS:]).sum())
    return min(hs, v)


def group_scenes(signatures: list[np.ndarray], black: list[bool]) -> list[int]:
    groups: list[int] = []
    scene = 0
    for i, sig in enumerate(signatures):
        if i > 0:
            new = black[i] or black[i - 1]
            if not new:
                best = max(similarity(sig, signatures[j]) for j in range(max(0, i - WINDOW), i))
                new = best < SIM_THRESHOLD
            if new:
                scene += 1
        groups.append(scene)
    return groups
