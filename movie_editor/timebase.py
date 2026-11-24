"""Exact time arithmetic.

All timeline positions are integer frames. Conversions use Fraction and a single
rounding rule (round half up) applied to absolute positions only, never to
accumulated durations, so no drift can build up.
"""
from __future__ import annotations

from fractions import Fraction

_NAMED_RATES = {
    "23.976": Fraction(24000, 1001),
    "29.97": Fraction(30000, 1001),
    "47.952": Fraction(48000, 1001),
    "59.94": Fraction(60000, 1001),
}


def parse_fps(value: str | int | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        fps = value
    elif isinstance(value, int):
        fps = Fraction(value)
    else:
        text = str(value).strip()
        if text in _NAMED_RATES:
            fps = _NAMED_RATES[text]
        elif "/" in text:
            num, den = text.split("/", 1)
            fps = Fraction(int(num), int(den))
        else:
            fps = Fraction(text)
    if fps <= 0:
        raise ValueError(f"Invalid frame rate: {value!r}")
    return fps


def fps_to_str(fps: Fraction) -> str:
    return f"{fps.numerator}/{fps.denominator}"


def round_half_up(value: Fraction) -> int:
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def ms_to_frame(ms: int, fps: Fraction) -> int:
    return round_half_up(Fraction(ms) * fps / 1000)


def frame_to_seconds(frame: int, fps: Fraction) -> Fraction:
    return Fraction(frame) / fps


def frame_to_ms(frame: int, fps: Fraction) -> int:
    return round_half_up(Fraction(frame) * 1000 / fps)


def seconds_to_frame(seconds: Fraction, fps: Fraction) -> int:
    return round_half_up(seconds * fps)


def samples_to_frame(samples: int, sample_rate: int, fps: Fraction) -> int:
    return round_half_up(Fraction(samples) * fps / sample_rate)


def format_seconds(seconds: Fraction) -> str:
    """Decimal seconds with microsecond precision, for ffmpeg arguments."""
    micros = round_half_up(seconds * 1_000_000)
    sign = "-" if micros < 0 else ""
    micros = abs(micros)
    return f"{sign}{micros // 1_000_000}.{micros % 1_000_000:06d}"


def format_timestamp(ms: int) -> str:
    """HH:MM:SS.mmm"""
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
