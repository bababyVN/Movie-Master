import sys
import subprocess
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import index_source_transcripts

files = [
    Path(r"F:\AME_caine_003\parts\part_01_batman\films\tdkr_wayne_grave_crying.mp4"),
    Path(r"F:\AME_caine_003\parts\part_01_batman\films\tdkr_florence_cafe_ending.mp4"),
    Path(r"F:\AME_caine_003\parts\part_01_batman\films\batman_begins_manor_burns_broll.mp4"),
    Path(r"F:\AME_caine_003\parts\part_02_interstellar\films\interstellar_endurance_saturn_broll.mp4"),
    Path(r"F:\AME_caine_003\parts\part_03_inception\films\inception_paris_folding_broll.mp4"),
]

idx = index_source_transcripts(files, Path(r"F:\AME_caine_003\transcripts"), model_size="base.en")
for k, segs in idx.items():
    print(f"=== {k} ({len(segs)} segs) ===")
    for s in segs[:12]:
        a = s["start_ms"] / 1000.0
        b = s["end_ms"] / 1000.0
        txt = s["text"].strip()
        print(f"  [{a:6.2f} -> {b:6.2f}] {txt}")

audit_dir = Path(r"F:\AME_caine_003\audit")
audit_dir.mkdir(parents=True, exist_ok=True)
for f in files:
    out_jpg = audit_dir / f"{f.stem}_sheet.jpg"
    vf = (
        "fps=0.3,scale=320:-1,"
        "drawtext=text=%{pts\\:hms}:x=5:y=5:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.6,"
        "tile=5x6"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(f), "-vf", vf, "-frames:v", "1", str(out_jpg)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("Sheet:", out_jpg)
