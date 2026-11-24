"""Streaming cut detector (own implementation of PySceneDetect's AdaptiveDetector idea).

Per frame (downscaled to ~128 px wide) we compute a content score: the mean absolute difference of
the H, S and V planes against the previous frame (scenedetect's ContentDetector metric). For
near-greyscale material (mean saturation < GREY_SAT on both frames) hue/saturation are noise, so the
score is the V difference alone; otherwise the mean of the three channels.

A frame i is a hard cut when
    score[i] >= min_content  and  score[i] / mean(score[i-W..i-1, i+1..i+W]) >= adaptive_ratio
(W = window frames each side), i.e. a spike compared with neighbouring motion. The detector therefore
decides with a delay of W frames.

Fades: every frame is classified black (mean luma < black_luma and luma std < black_std). A change of the
black state that persists for W+1 frames is also a cut, so fade-to-black / fade-from-black produce a
boundary at the threshold crossing and the black stretch becomes its own (flagged) shot.

Cuts closer than min_shot_ms to the previous cut are suppressed (short flashes merge into the shot).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import cv2
import numpy as np

GREY_SAT = 12.0


@dataclass(frozen=True)
class CutSettings:
    analysis_width: int = 128
    window: int = 2
    adaptive_ratio: float = 3.0
    min_content: float = 12.0
    strong_content: float = 40.0  # a score this high is a cut even when neighbours move a lot
    black_luma: float = 20.0
    black_std: float = 12.0
    min_shot_ms: int = 400

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameStat:
    i: int
    t_ms: int
    score: float
    black: bool
    luma: float
    motion: float  # mean abs luma diff vs previous frame (0..255)


class CutDetector:
    """Feed frames in order with push(); returns indices of frames that START a new shot."""

    def __init__(self, settings: CutSettings = CutSettings()):
        self.s = settings
        self.prev_hsv: np.ndarray | None = None
        self.prev_sat = 0.0
        self.buf: deque[FrameStat] = deque()
        self.last_cut_ms: int | None = None
        self.n = 0

    def analyse(self, frame_bgr: np.ndarray, t_ms: int) -> FrameStat:
        h, w = frame_bgr.shape[:2]
        aw = self.s.analysis_width
        small = cv2.resize(frame_bgr, (aw, max(2, int(round(h * aw / w)))), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        luma_mean, luma_std = cv2.meanStdDev(v)
        luma, std = float(luma_mean[0, 0]), float(luma_std[0, 0])
        sat = float(hsv[:, :, 1].mean())
        if self.prev_hsv is None:
            score = 0.0
            motion = 0.0
        else:
            d = cv2.mean(cv2.absdiff(hsv, self.prev_hsv))
            motion = d[2]
            if sat < GREY_SAT and self.prev_sat < GREY_SAT:
                score = d[2]
            else:
                score = (d[0] + d[1] + d[2]) / 3.0
        self.prev_hsv, self.prev_sat = hsv, sat
        stat = FrameStat(self.n, t_ms, score, luma < self.s.black_luma and std < self.s.black_std, luma, motion)
        self.n += 1
        return stat

    def push(self, stat: FrameStat) -> list[int]:
        self.buf.append(stat)
        W = self.s.window
        if len(self.buf) < 2 * W + 1:
            return []
        out = self._decide(W)
        self.buf.popleft()
        return out

    def flush(self) -> list[int]:
        """Decide the remaining buffered frames (end of stream)."""
        out: list[int] = []
        W = self.s.window
        while len(self.buf) > W:  # undecided frames sit at positions >= W; future window is truncated
            out += self._decide(W)
            self.buf.popleft()
        self.buf.clear()
        return out

    def _decide(self, k: int) -> list[int]:
        buf = self.buf
        cur = buf[k]
        if cur.i == 0:
            return []
        s = self.s
        is_cut = False
        if cur.score >= s.min_content:
            neigh = [buf[j].score for j in range(max(0, k - s.window), min(len(buf), k + s.window + 1)) if j != k]
            avg = sum(neigh) / len(neigh) if neigh else 0.0
            if cur.score >= s.strong_content and cur.score >= 2.0 * avg:
                is_cut = True
            elif cur.score / max(avg, 1e-3) >= s.adaptive_ratio:
                is_cut = True
        prev = buf[k - 1] if k >= 1 else None
        if not is_cut and prev is not None and prev.black != cur.black:
            if all(buf[j].black == cur.black for j in range(k, len(buf))):
                is_cut = True
        if not is_cut:
            return []
        if self.last_cut_ms is not None and cur.t_ms - self.last_cut_ms < s.min_shot_ms:
            return []
        if cur.t_ms < s.min_shot_ms:
            return []
        self.last_cut_ms = cur.t_ms
        return [cur.i]
