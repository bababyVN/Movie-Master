import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.timeline import Timeline

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
TR_DIR = BASE / "transcripts"
MANIFEST = json.loads((BASE / "narrator_all_manifest.json").read_text(encoding="utf-8"))

PARTS = [
    "part_00_hook",
    "part_01_batman",
    "part_02_interstellar",
    "part_03_inception",
    "part_04_prestige",
    "part_05_tenet",
    "part_06_ending",
]

out_cues = []
for pid in PARTS:
    tl = Timeline.load(PARTS_DIR / pid / "out" / "timeline.json")
    fps = Fraction(tl.fps)
    entries = {str(Path(e["wav_path"]).resolve()): e for e in MANIFEST[pid]}

    # Track which narrator entry index we are on as we encounter consecutive narrator blocks
    n_idx = 0
    i = 0
    out_cues.append(f"=== {pid} ===")
    while i < len(tl.clips):
        c = tl.clips[i]
        mode = (c.audio_mode or "narrator").lower()
        t0_ms = int(round(float(Fraction(c.start_frame) * 1000 / fps)))
        if mode == "pause_ambient":
            i += 1
            continue
        elif mode == "source":
            a_src = c.audio_source_path or c.source_path
            base_ss = c.audio_source_start_ms if c.audio_source_start_ms is not None else c.source_start_ms
            j = i + 1
            exp_ss = base_ss + int(round(float(Fraction(c.frames) * 1000 / fps)))
            while j < len(tl.clips):
                nx = tl.clips[j]
                if (nx.audio_mode or "").lower() != "source":
                    break
                nsrc = nx.audio_source_path or nx.source_path
                nss = nx.audio_source_start_ms if nx.audio_source_start_ms is not None else nx.source_start_ms
                if nsrc != a_src or abs(nss - exp_ss) > 60:
                    break
                exp_ss += int(round(float(Fraction(nx.frames) * 1000 / fps)))
                j += 1
            t1_ms = int(round(float(Fraction(tl.clips[j - 1].end_frame) * 1000 / fps)))
            block_dur_ms = t1_ms - t0_ms
            tr_path = TR_DIR / f"{Path(a_src).stem}.transcript.json"
            segs = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.is_file() else []
            for s in segs:
                ov_a = max(s["start_ms"], base_ss)
                ov_b = min(s["end_ms"], base_ss + block_dur_ms)
                if ov_b - ov_a >= 350:
                    cue_a = t0_ms + (ov_a - base_ss)
                    cue_b = t0_ms + (ov_b - base_ss)
                    out_cues.append(f"  [SRC {cue_a/1000:7.2f} -> {cue_b/1000:7.2f}] ({Path(a_src).stem}) {s['text'].strip()}")
            i = j
        else:
            # Consecutive narrator clips share entries[n_idx]
            ent = MANIFEST[pid][n_idx]
            n_idx += 1
            j = i + 1
            while j < len(tl.clips) and (tl.clips[j].audio_mode or "narrator").lower() == "narrator":
                # stop only if next clip narration has non-empty narration indicating new block
                if tl.clips[j].narration.strip():
                    break
                j += 1
            for ws in ent["whisper_segments"]:
                cue_a = t0_ms + ws["start_ms"]
                cue_b = t0_ms + ws["end_ms"]
                out_cues.append(f"  [NAR {cue_a/1000:7.2f} -> {cue_b/1000:7.2f}] {ws['text'].strip()}")
            i = j

p = BASE / "ALL_SPOKEN_CUES_ENGLISH.txt"
p.write_text("\n".join(out_cues), encoding="utf-8")
print("Wrote", p, "cues:", len(out_cues))
