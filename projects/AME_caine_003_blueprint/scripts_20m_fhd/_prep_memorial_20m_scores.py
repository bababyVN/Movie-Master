"""Prepare normalized seamless chapter scores for Memorial 20m FHD (Bản 1)."""
from __future__ import annotations

import wave
from pathlib import Path
import numpy as np

NORM_DIR = Path(r"F:\AME_caine_003\music\norm")
OUT_DIR = Path(r"F:\AME_caine_003\scripts_20m_fhd\memorial_scores")


def read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def write_wav_s16(path: Path, arr: np.ndarray, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def slice_or_loop(arr: np.ndarray, sr: int, start_s: float, dur_s: float) -> np.ndarray:
    s0 = int(round(start_s * sr))
    n = int(round(dur_s * sr))
    out = np.zeros(n, dtype=np.float32)
    pos = s0 % len(arr)
    filled = 0
    while filled < n:
        take = min(len(arr) - pos, n - filled)
        out[filled : filled + take] = arr[pos : pos + take]
        filled += take
        pos = 0
    return out


def crossfade_pair(a: np.ndarray, b: np.ndarray, sr: int, xfade_s: float = 4.0) -> np.ndarray:
    xf = min(int(xfade_s * sr), len(a) // 3, len(b) // 3)
    t = np.linspace(0.0, np.pi * 0.5, xf, dtype=np.float32)
    return np.concatenate([a[:-xf], a[-xf:] * np.cos(t) + b[:xf] * np.sin(t), b[xf:]])


def main() -> None:
    daylight, sr = read_wav_f32(NORM_DIR / "on_the_nature_of_daylight.wav")
    dear_bruce, _ = read_wav_f32(NORM_DIR / "dear_bruce.wav")
    inter, _ = read_wav_f32(NORM_DIR / "interstellar_score.wav")
    time_inc, _ = read_wav_f32(NORM_DIR / "time_inception.wav")

    # Part 0 Hook (~62s -> 80s)
    write_wav_s16(OUT_DIR / "score_part_00.wav", slice_or_loop(daylight, sr, 0.0, 80.0), sr)

    # Part 1 Batman (~320s -> 350s)
    b1 = slice_or_loop(dear_bruce, sr, 0.0, 128.0)
    b2 = slice_or_loop(dear_bruce, sr, 10.0, 122.0)
    b3 = slice_or_loop(dear_bruce, sr, 15.0, 115.0)
    write_wav_s16(OUT_DIR / "score_part_01.wav", crossfade_pair(crossfade_pair(b1, b2, sr, 4.0), b3, sr, 4.0), sr)

    # Part 2 Interstellar (~270s -> 300s)
    p2a = slice_or_loop(inter, sr, 5.0, 120.0)
    p2b = slice_or_loop(daylight, sr, 40.0, 190.0)
    write_wav_s16(OUT_DIR / "score_part_02.wav", crossfade_pair(p2a, p2b, sr, 4.5), sr)

    # Part 3 Inception (~185s -> 220s)
    write_wav_s16(OUT_DIR / "score_part_03.wav", slice_or_loop(time_inc, sr, 35.0, 220.0), sr)

    # Part 4 Prestige (~170s -> 205s)
    write_wav_s16(OUT_DIR / "score_part_04.wav", slice_or_loop(time_inc, sr, 0.0, 205.0), sr)

    # Part 5 Tenet (~200s -> 230s)
    p5a = slice_or_loop(dear_bruce, sr, 15.0, 85.0)
    p5b = slice_or_loop(daylight, sr, 130.0, 155.0)
    write_wav_s16(OUT_DIR / "score_part_05.wav", crossfade_pair(p5a, p5b, sr, 4.5), sr)

    # Part 6 Ending (~60s -> 85s)
    write_wav_s16(OUT_DIR / "score_part_06.wav", slice_or_loop(daylight, sr, 230.0, 85.0), sr)
    print(f"Prepared 7 extended scores -> {OUT_DIR}")


if __name__ == "__main__":
    main()
