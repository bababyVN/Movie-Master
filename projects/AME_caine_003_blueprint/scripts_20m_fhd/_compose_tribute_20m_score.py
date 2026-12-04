"""Compose unified seamless 5-Act Tribute score + aligned per-Act slices for Bản 2."""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
import numpy as np

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.tribute import _read_wav_stereo_f32, _write_wav_stereo_s16, compose_multi_song_score

BASE = Path(r"F:\AME_caine_003")
OUT_ROOT = BASE / "tribute_20m_fhd"
SCORES_DIR = OUT_ROOT / "scores"


def main() -> None:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUT_ROOT / "summary.json").read_text(encoding="utf-8"))
    acts = summary["acts"]
    durs = {a["act_id"]: float(a["duration_s"]) for a in acts}

    # Compose continuous 5-Act seamless score matching exact act durations (Act IV starts @50.05s so drum drop aligns @51.375s!)
    tracks = [
        {
            "path": str(BASE / "tribute_poc" / "music" / "song1_the_machine.m4a"),
            "start_s": 0.0,
            "duration_s": durs["act_01_shadow"],
            "fade_in_ms": 800,
        },
        {
            "path": str(BASE / "tribute_poc" / "music" / "song2_valor_is_dead.m4a"),
            "start_s": 0.0,
            "duration_s": durs["act_02_time"],
            "crossfade_ms": 2200,
        },
        {
            "path": str(BASE / "music" / "norm" / "time_inception.wav"),
            "start_s": 15.0,
            "duration_s": durs["act_03_illusion"],
            "crossfade_ms": 2200,
        },
        {
            "path": str(BASE / "tribute_poc" / "music" / "song3_shattered_empire.m4a"),
            "start_s": 50.05,
            "duration_s": durs["act_04_defiance"],
            "crossfade_ms": 1200,
            "pre_drop_breath_ms": 500,
        },
        {
            "path": str(BASE / "music" / "norm" / "on_the_nature_of_daylight.wav"),
            "start_s": 85.0,
            "duration_s": durs["act_05_daylight"] + 6.0,
            "crossfade_ms": 2600,
            "fade_out_ms": 2800,
        },
    ]

    master_wav = SCORES_DIR / "score_master_20m.wav"
    _, beat_info = compose_multi_song_score(tracks, master_wav, sample_rate=24000, target_lufs=-18.0)

    # Slice exact per-Act sections from master_wav so rendered per-Act stems concatenate bit-for-bit seamlessly
    arr, sr = _read_wav_stereo_f32(master_wav)
    cursor_s = 0.0
    for idx, a in enumerate(acts, 1):
        aid = a["act_id"]
        d_s = float(a["duration_s"])
        s0 = int(round(cursor_s * sr))
        n_samp = int(round(d_s * sr))
        sl = arr[s0 : s0 + n_samp]
        if len(sl) < n_samp:
            sl = np.vstack([sl, np.zeros((n_samp - len(sl), 2), dtype=np.float32)])
        p_act = SCORES_DIR / f"score_{aid}.wav"
        _write_wav_stereo_s16(p_act, sl, sr)
        print(f"Wrote {p_act.name}: {len(sl)/sr:.3f}s (offset {cursor_s:.3f}s)")
        cursor_s += d_s

    print(f"Unified score {master_wav} ready ({len(arr)/sr:.2f}s, {len(beat_info.beat_times_ms)} beats)")


if __name__ == "__main__":
    main()
