"""Analyze music tracks with movie_editor.tribute for the 5-Act Tribute 20m score."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.tribute import analyze_music_beats

OUT_DIR = Path(r"F:\AME_caine_003\tribute_20m_fhd\beats")
TRACKS = {
    "act1_machine": Path(r"F:\AME_caine_003\tribute_poc\music\song1_the_machine.m4a"),
    "act2_valor": Path(r"F:\AME_caine_003\tribute_poc\music\song2_valor_is_dead.m4a"),
    "act3_time": Path(r"F:\AME_caine_003\music\norm\time_inception.wav"),
    "act4_shattered": Path(r"F:\AME_caine_003\tribute_poc\music\song3_shattered_empire.m4a"),
    "act5_daylight": Path(r"F:\AME_caine_003\music\norm\on_the_nature_of_daylight.wav"),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for k, p in TRACKS.items():
        ba = analyze_music_beats(p)
        out = OUT_DIR / f"{k}.json"
        out.write_text(json.dumps({
            "duration_ms": ba.duration_ms,
            "tempo_bpm": ba.tempo_bpm,
            "beat_times_ms": ba.beat_times_ms,
            "downbeats_ms": ba.downbeats_ms,
            "drop_times_ms": ba.drop_times_ms,
        }), encoding="utf-8")
        summary[k] = {"duration_s": round(ba.duration_ms / 1000.0, 2), "tempo_bpm": round(ba.tempo_bpm, 1), "beats": len(ba.beat_times_ms)}
        print(f"{k}: {summary[k]}", flush=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
