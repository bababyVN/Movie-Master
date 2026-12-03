import subprocess
from pathlib import Path

jobs = [
    ("florence_cafe_215_285", r"F:\AME_caine_003\parts\part_01_batman\films\tdkr_florence_cafe_ending.mp4", 215, 70, "fps=0.5,scale=320:-1,tile=7x5"),
    ("manor_fire_90_114", r"F:\AME_caine_003\parts\part_01_batman\films\batman_begins_manor_burns_broll.mp4", 90, 24, "fps=1,scale=320:-1,tile=6x4"),
    ("paris_fold_45_115", r"F:\AME_caine_003\parts\part_03_inception\films\inception_paris_folding_broll.mp4", 45, 70, "fps=0.5,scale=320:-1,tile=7x5"),
    ("inception_end_130_265", r"F:\AME_caine_003\parts\part_03_inception\films\inception_ending_airport_home.mp4", 130, 135, "fps=0.25,scale=320:-1,tile=7x5"),
    ("saturn_space_135_255", r"F:\AME_caine_003\parts\part_02_interstellar\films\interstellar_endurance_saturn_broll.mp4", 135, 120, "fps=0.25,scale=320:-1,tile=6x5"),
    ("prestige_3acts_0_127", r"F:\AME_caine_003\parts\part_04_prestige\films\prestige_three_acts_cutter.mp4", 0, 127, "fps=0.25,scale=320:-1,tile=6x6"),
    ("tenet_lunch_0_174", r"F:\AME_caine_003\parts\part_05_tenet\films\tenet_crosby_lunch_goodbye.mp4", 0, 174, "fps=0.2,scale=320:-1,tile=6x6"),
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
