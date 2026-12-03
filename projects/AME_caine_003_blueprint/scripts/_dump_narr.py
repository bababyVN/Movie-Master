import json
from pathlib import Path

m = json.load(open(r"F:\AME_caine_003\narrator_all_manifest.json", encoding="utf-8"))
lines = []
for pid, entries in m.items():
    lines.append(f"=== {pid} ===")
    for e in entries:
        idx = e["narr_idx"]
        dur = e["duration_s"]
        lines.append(f"  narr_{idx:02d} ({dur:.3f}s):")
        for w in e["whisper_segments"]:
            a = w["start_ms"] / 1000.0
            b = w["end_ms"] / 1000.0
            lines.append(f"    [{a:6.2f} -> {b:6.2f}] {w['text']}")
p = Path(r"F:\AME_caine_003\narrator_whisper_readable.txt")
p.write_text("\n".join(lines), encoding="utf-8")
print("Wrote", len(lines), "lines")
