"""Temporary allocator for milestone 1: spreads clips across sources without overlap.

This is NOT the AI matcher. It exists so the render/verify pipeline can be tested
end to end on real films. It guarantees no source interval is used twice.
"""
from __future__ import annotations

import random
from fractions import Fraction

from .media import SourceInfo
from .timebase import round_half_up
from .timeline import Timeline


def spread_allocate(timeline: Timeline, sources: list[SourceInfo], head_skip_ms: int = 90_000,
                    tail_skip_ms: int = 150_000, seed: int = 7) -> list[str]:
    """Assign every unlocked clip a unique, non-overlapping source window. Returns warnings."""
    warnings: list[str] = []
    clips = [c for c in timeline.clips if not c.locked]
    if not sources:
        for clip in clips:
            clip.status, clip.source_path, clip.source_start_ms = "placeholder", None, None
        return ["no sources given: all clips are placeholders"]

    def need_ms(clip) -> int:
        return round_half_up(Fraction(clip.frames) * 1000 / timeline.fps) + 200

    max_need = max(need_ms(c) for c in clips) if clips else 1
    usable = []
    for src in sources:
        head = min(head_skip_ms, src.duration_ms // 20)
        tail = min(tail_skip_ms, src.duration_ms // 20)
        length = max(0, src.duration_ms - head - tail)
        usable.append((src, head, length, length // max_need))
    capacity = sum(u[3] for u in usable)
    n_assign = min(len(clips), capacity)
    if n_assign < len(clips):
        warnings.append(f"not enough footage: {len(clips) - n_assign} of {len(clips)} clips become placeholders")

    # Proportional share per source (never above capacity), interleaved so neighbours differ.
    shares = [n_assign * u[3] / capacity if capacity else 0 for u in usable]
    counts = [int(s) for s in shares]
    for i in sorted(range(len(shares)), key=lambda i: shares[i] - counts[i], reverse=True)[: n_assign - sum(counts)]:
        counts[i] += 1

    rng = random.Random(seed)
    slots: list[list[int]] = []
    for (_, head, length, _), count in zip(usable, counts):
        width = length // count if count else 0
        positions = [head + j * width for j in range(count)]
        rng.shuffle(positions)
        slots.append(positions)
    slot_width = [(u[2] // c if c else 0) for u, c in zip(usable, counts)]

    taken = [0] * len(usable)
    assigned_so_far = 0
    for k, clip in enumerate(clips):
        # Spread placeholders evenly instead of piling them at the end.
        if ((2 * k + 2) * n_assign + len(clips)) // (2 * len(clips)) == assigned_so_far:
            clip.status, clip.source_path, clip.source_start_ms = "placeholder", None, None
            continue
        assigned_so_far += 1
        i = min((j for j in range(len(usable)) if taken[j] < counts[j]), key=lambda j: (taken[j] + 1) / counts[j])
        start = slots[i][taken[i]] + (slot_width[i] - need_ms(clip)) // 2
        taken[i] += 1
        clip.status, clip.source_path, clip.source_start_ms = "assigned", str(usable[i][0].path), start
    return warnings
