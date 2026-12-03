import json
import subprocess
from pathlib import Path

names = [
    "tdkr_florence_cafe_ending",
    "tdkr_wayne_grave_crying",
    "batman_begins_manor_burns_broll",
    "interstellar_endurance_saturn_broll",
    "inception_paris_folding_broll",
]
for name in names:
    p = Path(r"F:\AME_caine_003\transcripts") / f"{name}.transcript.json"
    data = json.load(open(p, encoding="utf-8"))
    print(f"=== {name} ({len(data)} segs) ===")
    for s in data:
        a = s["start_ms"] / 1000.0
        b = s["end_ms"] / 1000.0
        txt = s["text"].strip()
        print(f"  [{a:6.2f} -> {b:6.2f}] {txt}")

files = [
    Path(r"F:\AME_caine_003\parts\part_01_batman\films\tdkr_wayne_grave_crying.mp4"),
    Path(r"F:\AME_caine_003\parts\part_01_batman\films\tdkr_florence_cafe_ending.mp4"),
    Path(r"F:\AME_caine_003\parts\part_01_batman\films\batman_begins_manor_burns_broll.mp4"),
    Path(r"F:\AME_caine_003\parts\part_02_interstellar\films\interstellar_endurance_saturn_broll.mp4"),
    Path(r"F:\AME_caine_003\parts\part_03_inception\films\inception_paris_folding_broll.mp4"),
]
for f in files:
    out_jpg = Path(r"F:\AME_caine_003\audit") / f"{f.stem}_sheet.jpg"
    dur = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(f),
            ],
            text=True,
        ).strip()
    )
    step = max(dur / 24.0, 0.5)
    vf = f"fps=1/{step:.2f},scale=320:-1,tile=6x4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(f), "-vf", vf, "-frames:v", "1", str(out_jpg)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Sheet {out_jpg.name}: dur={dur:.1f}s (step={step:.2f}s)")
