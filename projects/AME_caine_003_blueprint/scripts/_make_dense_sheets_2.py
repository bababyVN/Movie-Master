import subprocess
from pathlib import Path

jobs = [
    ("inter_plan_a_full", r"F:\AME_caine_003\parts\part_02_interstellar\films\interstellar_brand_plan_a.mp4", 0, 285, "fps=0.12,scale=320:-1,tile=6x6"),
    ("inter_conf_full", r"F:\AME_caine_003\parts\part_02_interstellar\films\interstellar_brand_confession.mp4", 0, 293, "fps=0.12,scale=320:-1,tile=6x6"),
    ("inception_paris_talk", r"F:\AME_caine_003\parts\part_03_inception\films\inception_miles_cobb_paris.mp4", 0, 143, "fps=0.25,scale=320:-1,tile=6x6"),
    ("prestige_angier_full", r"F:\AME_caine_003\parts\part_04_prestige\films\prestige_cutter_angier_talk.mp4", 0, 260, "fps=0.13,scale=320:-1,tile=6x6"),
    ("tribute_archive_clean", r"F:\AME_caine_003\parts\part_05_tenet\films\caine_nolan_tribute_archive.mp4", 180, 118, "fps=0.25,scale=320:-1,tile=6x5"),
]
out_dir = Path(r"F:\AME_caine_003\audit\dense")
out_dir.mkdir(parents=True, exist_ok=True)
for name, src, ss, dur, vf in jobs:
    out_jpg = out_dir / f"{name}.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(ss), "-t", str(dur), "-i", src, "-vf", vf, "-frames:v", "1", str(out_jpg)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("Wrote", out_jpg.name)
