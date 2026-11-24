from fractions import Fraction

from hypothesis import given, strategies as st

from movie_editor.timebase import (format_seconds, frame_to_ms, ms_to_frame, parse_fps, round_half_up,
                                   samples_to_frame)

FPS_VALUES = [Fraction(24), Fraction(25), Fraction(30), Fraction(60), Fraction(24000, 1001), Fraction(30000, 1001)]


def test_round_half_up_is_not_bankers():
    assert round_half_up(Fraction(5, 2)) == 3
    assert round_half_up(Fraction(7, 2)) == 4
    assert round_half_up(Fraction(-5, 2)) == -2
    assert round_half_up(Fraction(249, 100)) == 2


def test_parse_fps():
    assert parse_fps("24") == 24
    assert parse_fps("30000/1001") == Fraction(30000, 1001)
    assert parse_fps("23.976") == Fraction(24000, 1001)
    assert parse_fps(25) == 25


def test_ms_to_frame_examples():
    assert ms_to_frame(0, Fraction(24)) == 0
    assert ms_to_frame(1000, Fraction(24)) == 24
    assert ms_to_frame(20, Fraction(25)) == 1  # 0.5 frame -> up
    assert ms_to_frame(3_600_000, Fraction(30000, 1001)) == 107892


@given(st.integers(0, 10 * 3_600_000), st.sampled_from(FPS_VALUES))
def test_frame_error_at_most_half_frame(ms, fps):
    frame = ms_to_frame(ms, fps)
    assert abs(Fraction(frame) / fps - Fraction(ms, 1000)) <= Fraction(1, 2) / fps


@given(st.integers(0, 10 * 3_600_000), st.integers(0, 10 * 3_600_000), st.sampled_from(FPS_VALUES))
def test_monotonic(a, b, fps):
    if a <= b:
        assert ms_to_frame(a, fps) <= ms_to_frame(b, fps)


@given(st.integers(0, 2_000_000), st.sampled_from(FPS_VALUES))
def test_frame_ms_roundtrip(frame, fps):
    assert ms_to_frame(frame_to_ms(frame, fps), fps) == frame


def test_samples_to_frame():
    assert samples_to_frame(48000 * 3600, 48000, Fraction(24)) == 86400
    assert samples_to_frame(1000, 48000, Fraction(24)) == 1  # exactly half a frame rounds up
    assert samples_to_frame(999, 48000, Fraction(24)) == 0


def test_format_seconds():
    assert format_seconds(Fraction(1, 3)) == "0.333333"
    assert format_seconds(Fraction(7261, 1000)) == "7.261000"
