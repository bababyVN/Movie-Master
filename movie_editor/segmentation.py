"""Split the timeline into clips of min..max length with dynamic programming.

Cuts are attracted to narration boundaries (sentence ends, pauses) but never
forced onto subtitle edges, so short subtitles do not create short clips.
Chapter starts act as hard anchors whenever that remains feasible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .srt import Cue
from .timebase import ms_to_frame


@dataclass(frozen=True)
class ClipSpan:
    start_frame: int
    end_frame: int

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class SegmentationConfig:
    min_ms: int = 3000
    max_ms: int = 5000
    pref_low_ms: int = 3500
    pref_high_ms: int = 4500
    snap_window_ms: int = 450
    sentence_cut_cost: float = 0.0
    start_cut_cost: float | None = None
    start_lead_ms: int = 80  # positive = cut slightly before speech; negative (e.g. -200) = delay cut after speech starts
    clause_cut_cost: float | None = None
    pause_cut_cost: float | None = None
    pause_min_ms: int = 250
    line_cut_cost: float = 0.35
    free_cut_cost: float = 1.0
    length_weight: float = 1.0

    def frame_bounds(self, fps: Fraction) -> tuple[int, int, int, int]:
        min_f = max(1, ms_to_frame(self.min_ms, fps))
        max_f = max(min_f, ms_to_frame(self.max_ms, fps))
        low = min(max(min_f, ms_to_frame(self.pref_low_ms, fps)), max_f)
        high = min(max(low, ms_to_frame(self.pref_high_ms, fps)), max_f)
        return min_f, max_f, low, high


def _ends_clause(text: str) -> bool:
    stripped = text.rstrip(" \"')]}»”’")
    return bool(stripped) and stripped.endswith((",", ";", ":", "—", "–", "-"))


def is_feasible(n: int, min_f: int, max_f: int) -> bool:
    if n == 0:
        return True
    k = -(-n // max_f)
    return k * min_f <= n


def build_cut_costs(total_frames: int, cues: list[Cue], fps: Fraction, config: SegmentationConfig) -> list[float]:
    costs = [config.free_cut_cost] * (total_frames + 1)
    window = max(1, ms_to_frame(config.snap_window_ms, fps))

    def apply(point: int, base: float) -> None:
        for delta in range(-window, window + 1):
            frame = point + delta
            if 0 < frame < total_frames:
                value = base + (config.free_cut_cost - base) * abs(delta) / (window + 1)
                if value < costs[frame]:
                    costs[frame] = value

    for idx, cue in enumerate(cues):
        if cue.ends_sentence:
            end_base = config.sentence_cut_cost
        elif config.clause_cut_cost is not None and _ends_clause(cue.text):
            end_base = config.clause_cut_cost
        else:
            end_base = config.line_cut_cost
        apply(ms_to_frame(cue.end_ms, fps), end_base)
        prev = cues[idx - 1] if idx > 0 else None
        is_new_turn = prev is None or prev.ends_sentence or (cue.start_ms - prev.end_ms >= config.pause_min_ms)
        if config.start_cut_cost is not None and is_new_turn:
            start_pt = max(0, cue.start_ms - config.start_lead_ms)
            if config.start_lead_ms < 0 and cue.end_ms > cue.start_ms:
                start_pt = min(cue.end_ms, start_pt)
            apply(ms_to_frame(start_pt, fps), config.start_cut_cost)
        else:
            apply(ms_to_frame(cue.start_ms, fps), config.line_cut_cost)

    if config.pause_cut_cost is not None:
        for a, b in zip(cues, cues[1:]):
            if b.start_ms - a.end_ms >= config.pause_min_ms:
                apply(ms_to_frame((a.end_ms + b.start_ms) // 2, fps), config.pause_cut_cost)
    return costs


def _length_costs(min_f: int, max_f: int, low: int, high: int, weight: float) -> list[float]:
    costs = [math.inf] * (max_f + 1)
    center = (low + high) / 2
    half = max(1.0, (high - low) / 2)
    for length in range(min_f, max_f + 1):
        if low <= length <= high:
            cost = 0.02 * ((length - center) / half) ** 2
        elif length < low:
            cost = ((low - length) / (low - min_f + 1)) ** 2
        else:
            cost = ((length - high) / (max_f - high + 1)) ** 2
        costs[length] = cost * weight
    return costs


def segment_range(start: int, end: int, min_f: int, max_f: int, cut_costs: list[float], length_costs: list[float]) -> list[ClipSpan] | None:
    n = end - start
    if n == 0:
        return []
    inf = math.inf
    best = [inf] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0
    for p in range(min_f, n + 1):
        cut = 0.0 if p == n else cut_costs[start + p]
        top = inf
        arg = -1
        for q in range(max(0, p - max_f), p - min_f + 1):
            value = best[q]
            if value == inf:
                continue
            value += length_costs[p - q]
            if value < top:
                top = value
                arg = q
        if arg >= 0:
            best[p] = top + cut
            back[p] = arg
    if best[n] == inf:
        return None
    spans: list[ClipSpan] = []
    p = n
    while p > 0:
        q = back[p]
        spans.append(ClipSpan(start + q, start + p))
        p = q
    spans.reverse()
    return spans


def _select_anchors(start: int, end: int, anchors: list[int], min_f: int, max_f: int) -> list[int]:
    kept: list[int] = []
    last = start
    for anchor in sorted(a for a in set(anchors) if start < a < end):
        if is_feasible(anchor - last, min_f, max_f) and anchor - last > 0:
            kept.append(anchor)
            last = anchor
    while kept and not is_feasible(end - kept[-1], min_f, max_f):
        kept.pop()
    return kept


def plan_clips(
    total_frames: int,
    cues: list[Cue],
    fps: Fraction,
    config: SegmentationConfig = SegmentationConfig(),
    anchors: list[int] | None = None,
    locked: list[ClipSpan] | None = None,
) -> tuple[list[ClipSpan], list[str]]:
    """Cover [0, total_frames) exactly with contiguous clips."""
    if total_frames <= 0:
        raise ValueError("total_frames must be positive")
    min_f, max_f, low, high = config.frame_bounds(fps)
    cut_costs = build_cut_costs(total_frames, cues, fps, config)
    warnings: list[str] = []

    locked = sorted(locked or [], key=lambda s: s.start_frame)
    for a, b in zip(locked, locked[1:]):
        if b.start_frame < a.end_frame:
            raise ValueError("locked clips overlap")
    for span in locked:
        if span.start_frame < 0 or span.end_frame > total_frames or span.frames <= 0:
            raise ValueError(f"locked clip out of range: {span}")

    free_ranges: list[tuple[int, int]] = []
    cursor = 0
    for span in locked:
        free_ranges.append((cursor, span.start_frame))
        cursor = span.end_frame
    free_ranges.append((cursor, total_frames))

    result: list[ClipSpan] = list(locked)
    for start, end in free_ranges:
        if end <= start:
            continue
        points = [start, *_select_anchors(start, end, anchors or [], min_f, max_f), end]
        for a, b in zip(points, points[1:]):
            result.extend(_segment_with_fallback(a, b, min_f, max_f, low, high, config, cut_costs, warnings))

    result.sort(key=lambda s: s.start_frame)
    assert_contiguous(result, total_frames)
    return result, warnings


def _segment_with_fallback(a, b, min_f, max_f, low, high, config, cut_costs, warnings) -> list[ClipSpan]:
    n = b - a
    if n < min_f:
        warnings.append(f"frames {a}-{b}: only {n} frames available, clip shorter than minimum")
        return [ClipSpan(a, b)]
    spans = segment_range(a, b, min_f, max_f, cut_costs, _length_costs(min_f, max_f, low, high, config.length_weight))
    if spans is not None:
        return spans
    relaxed = max_f + min_f
    warnings.append(f"frames {a}-{b}: {n} frames cannot be split into {min_f}-{max_f} frame clips; max relaxed to {relaxed}")
    spans = segment_range(a, b, min_f, relaxed, cut_costs, _length_costs(min_f, relaxed, low, high, config.length_weight))
    if spans is None:
        return [ClipSpan(a, b)]
    return spans


def assert_contiguous(spans: list[ClipSpan], total_frames: int) -> None:
    if not spans or spans[0].start_frame != 0:
        raise AssertionError("timeline must start at frame 0")
    for a, b in zip(spans, spans[1:]):
        if a.end_frame != b.start_frame:
            raise AssertionError(f"gap/overlap between {a} and {b}")
    for span in spans:
        if span.frames <= 0:
            raise AssertionError(f"empty clip {span}")
    if spans[-1].end_frame != total_frames:
        raise AssertionError(f"timeline ends at {spans[-1].end_frame}, expected {total_frames}")
