import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.render import RenderSettings, concat_master, render_timeline
from movie_editor.timeline import Timeline

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
AUDIT_DIR = BASE / "audit" / "parts"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def ffprobe_frames_and_dur(path: Path) -> tuple[int, float]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames:format=duration",
            "-of",
            "default=noprint_wrappers=1",
            str(path),
        ],
        text=True,
    )
    nb = 0
    dur = 0.0
    for line in out.splitlines():
        if line.startswith("nb_read_frames="):
            nb = int(line.split("=", 1)[1])
        elif line.startswith("duration="):
            dur = float(line.split("=", 1)[1])
    return nb, dur


def main():
    summary = json.loads((BASE / "parts_timeline_summary.json").read_text(encoding="utf-8"))
    settings = RenderSettings(
        fps=Fraction(24, 1),
        width=1920,
        height=1080,
        crf=18,
        preset="medium",
        threads_per_job=4,
        bframes=0,
    )

    for idx, info in enumerate(summary):
        pid = info["part_id"]
        out_dir = PARTS_DIR / pid / "out"
        tl = Timeline.load(out_dir / "timeline.json")
        print(f"\n=== RENDERING {pid} ({len(tl.clips)} clips, {tl.total_frames} frames) ===", flush=True)
        render_timeline(tl, out_dir, settings, workers=6)
        concat_master(tl, out_dir, settings)

        raw_mp4 = out_dir / "master_video.mp4"
        faded_mp4 = out_dir / "master_video_faded.mp4"
        dur_s = float(info["duration_s"])
        fi = 1.2 if idx == 0 else 0.45
        fo = 3.0 if idx == len(summary) - 1 else 0.45
        fo_st = max(0.0, dur_s - fo)
        vf = f"fade=t=in:st=0:d={fi:.2f},fade=t=out:st={fo_st:.3f}:d={fo:.2f},format=yuv420p"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_mp4),
                "-vf", vf,
                "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-bf", "0", "-pix_fmt", "yuv420p",
                "-r", "24", "-an",
                str(faded_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        nb, vd = ffprobe_frames_and_dur(faded_mp4)
        print(f"  Verified {pid}: {nb} frames (expected {tl.total_frames}), dur={vd:.3f}s", flush=True)
        if nb != tl.total_frames:
            raise RuntimeError(f"Frame mismatch on {pid}: {nb} != {tl.total_frames}")

        # Build clean visual audit contact sheet (~30 tiles evenly spaced across entire part)
        step = max(dur_s / 30.0, 1.0)
        sheet_jpg = AUDIT_DIR / f"render_{pid}.jpg"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(faded_mp4),
                "-vf", f"fps=1/{step:.2f},scale=320:-1,tile=6x5",
                "-frames:v", "1",
                str(sheet_jpg),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"  Sheet: {sheet_jpg}", flush=True)

    print("\nALL 7 PARTS RENDERED & VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
