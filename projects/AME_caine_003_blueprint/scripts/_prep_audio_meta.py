import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import transcribe_whisper_segments

# 1. Normalize all 4 scores to 24kHz mono WAV at -18 LUFS
music_dir = Path(r"F:\AME_caine_003\music")
norm_dir = music_dir / "norm"
norm_dir.mkdir(parents=True, exist_ok=True)
for src in sorted(music_dir.iterdir()):
    if src.is_dir():
        continue
    dst = norm_dir / f"{src.stem}.wav"
    if not dst.exists():
        print("Normalizing music:", src.name)
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src),
                "-ar", "24000", "-ac", "1",
                "-af", "loudnorm=I=-18:TP=-2.0:LRA=9",
                "-c:a", "pcm_s16le", str(dst),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print("Ready:", dst.name)

# 2. Transcribe all narrator WAVs for word-accurate subtitle slicing and cut points
manifest_path = Path(r"F:\AME_caine_003\narrator_all_manifest.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
for pid, entries in manifest.items():
    for ent in entries:
        wp = Path(ent["wav_path"])
        segs = transcribe_whisper_segments(wp, model_size="base.en")
        ent["whisper_segments"] = segs
        print(f"Transcribed {pid}/{wp.name}: {len(segs)} segs ({ent['duration_s']}s)")
    tpath = Path(r"F:\AME_caine_003\parts") / pid / "narrator_wavs" / "narrator_manifest.json"
    tpath.write_text(json.dumps(entries, indent=2), encoding="utf-8")

manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("ALL NARRATOR WHISPER TIMESTAMPS SAVED.")
