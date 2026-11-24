from fractions import Fraction

import pytest
from hypothesis import given, settings, strategies as st

from movie_editor.segmentation import ClipSpan, SegmentationConfig, is_feasible, plan_clips
from movie_editor.srt import parse_srt
from movie_editor.synthetic import lorem_script, text_to_cues
from movie_editor.timebase import ms_to_frame
from movie_editor.timeline import build_timeline
from movie_editor.srt import SrtDocument

FPS = Fraction(24)
CFG = SegmentationConfig()
MIN_F, MAX_F, _, _ = CFG.frame_bounds(FPS)


def _check(spans, total):
    assert spans[0].start_frame == 0
    assert spans[-1].end_frame == total
    for a, b in zip(spans, spans[1:]):
        assert a.end_frame == b.start_frame
    assert sum(s.frames for s in spans) == total


@pytest.mark.parametrize("n", range(0, 400))
def test_feasibility_matches_bruteforce(n):
    brute = n == 0 or any(k * MIN_F <= n <= k * MAX_F for k in range(1, n // MIN_F + 1))
    assert is_feasible(n, MIN_F, MAX_F) == brute


@settings(max_examples=60, deadline=None)
@given(st.integers(MIN_F, 24 * 600), st.integers(0, 10_000))
def test_any_feasible_length_respects_bounds(total, seed):
    cues = text_to_cues(lorem_script(total / 24 / 60 + 0.2, seed=seed), seed=seed)
    spans, warnings = plan_clips(total, cues, FPS, CFG)
    _check(spans, total)
    if is_feasible(total, MIN_F, MAX_F):
        assert not warnings
        assert all(MIN_F <= s.frames <= MAX_F for s in spans)


def test_two_thousand_clips_no_drift():
    cues = text_to_cues(lorem_script(140, seed=3), seed=3)
    total = ms_to_frame(cues[-1].end_ms, FPS)
    spans, warnings = plan_clips(total, cues, FPS, CFG)
    _check(spans, total)
    assert len(spans) >= 2000
    assert not warnings
    assert all(MIN_F <= s.frames <= MAX_F for s in spans)
    lengths = {s.frames for s in spans}
    assert len(lengths) > 10  # varied, not a fixed length


def test_cuts_prefer_sentence_ends():
    cues = text_to_cues(lorem_script(10, seed=5), seed=5)
    total = ms_to_frame(cues[-1].end_ms, FPS)
    spans, _ = plan_clips(total, cues, FPS, CFG)
    ends = {ms_to_frame(c.end_ms, FPS) for c in cues if c.ends_sentence}

    def share(cuts):
        return sum(1 for x in cuts if any(abs(x - e) <= 3 for e in ends)) / len(cuts)

    planned = share([s.end_frame for s in spans[:-1]])
    fixed = share(list(range(96, total, 96)))  # naive fixed 4 s cuts
    assert planned > 0.35
    assert planned > 5 * fixed


def test_locked_clips_untouched_and_total_kept():
    cues = text_to_cues(lorem_script(5, seed=1), seed=1)
    total = ms_to_frame(cues[-1].end_ms, FPS)
    first, _ = plan_clips(total, cues, FPS, CFG)
    locked = [first[3], first[10], first[11]]
    second, _ = plan_clips(total, cues, FPS, CFG, locked=locked)
    _check(second, total)
    for span in locked:
        assert span in second


def test_infeasible_gap_between_locks_is_reported():
    locked = [ClipSpan(0, 100), ClipSpan(130, 230)]  # 30-frame hole < 3 s
    spans, warnings = plan_clips(400, [], FPS, CFG, locked=locked)
    _check(spans, 400)
    assert any("shorter than minimum" in w for w in warnings)


def test_chapter_anchor_is_a_cut():
    text = "Intro sentence one. Intro two.\n\nNumber 12, Rita Hayworth — The Star.\n\n" + lorem_script(2, chapters=1, seed=2)
    cues = text_to_cues(text, seed=2)
    doc = SrtDocument(cues)
    total = ms_to_frame(doc.end_ms, FPS)
    tl = build_timeline(doc, FPS, total)
    rita = next(c for c in cues if c.text.startswith("Number 12"))
    starts = {c.start_frame for c in tl.clips}
    assert ms_to_frame(rita.start_ms, FPS) in starts
    assert tl.clips[0].filename == "0001_ch00.mp4"
    assert any(c.chapter == "ch12" for c in tl.clips)


def test_fractional_fps():
    fps = Fraction(30000, 1001)
    cues = text_to_cues(lorem_script(3, seed=9), seed=9)
    total = ms_to_frame(cues[-1].end_ms, fps)
    spans, warnings = plan_clips(total, cues, fps, CFG)
    _check(spans, total)
    lo, hi, _, _ = CFG.frame_bounds(fps)
    assert all(lo <= s.frames <= hi for s in spans)
