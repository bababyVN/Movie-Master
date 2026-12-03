import subprocess
import sys
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import index_source_transcripts

fhd_dir = Path(r"F:\AME_caine_003\tribute_poc\fhd_sources")
files = [
    fhd_dir / "batman_why_we_fall_fhd.mp4",
    fhd_dir / "interstellar_dylan_thomas_fhd.mp4",
]
idx = index_source_transcripts(files, Path(r"F:\AME_caine_003\transcripts"), model_size="base.en")
for p, segs in idx.items():
    print(f"=== {Path(p).name} ({len(segs)} segs) ===")
    for s in segs[:25]:
        print(f"  [{s['start_ms']/1000:6.2f} -> {s['end_ms']/1000:6.2f}] {s['text'].strip()}")
    if len(segs) > 25:
        print(f"  ... ({len(segs)-25} more)")

for f in files:
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(f)], text=True).strip())
    step = max(dur / 24.0, 0.5)
    out_jpg = fhd_dir / f"{f.stem}_sheet.jpg"
    subprocess.run(["ffmpeg", "-y", "-i", str(f), "-vf", f"fps=1/{step:.2f},scale=320:-1,tile=6x4", "-frames:v", "1", str(out_jpg)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Sheet {out_jpg.name}: dur={dur:.1f}s (step={step:.2f}s)")
