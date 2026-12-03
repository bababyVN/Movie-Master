import json
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.render import burn_subtitles, mux_voice

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
FINAL_DIR = BASE / "final"
AUDIT_DIR = BASE / "audit" / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def concat_wavs_exact(wav_paths: list[Path], out_wav: Path) -> int:
    total_frames = 0
    with wave.open(str(out_wav), "wb") as ow:
        for i, wp in enumerate(wav_paths):
            with wave.open(str(wp), "rb") as iw:
                if i == 0:
                    ow.setnchannels(iw.getnchannels())
                    ow.setsampwidth(iw.getsampwidth())
                    ow.setframerate(iw.getframerate())
                data = iw.readframes(iw.getnframes())
                total_frames += iw.getnframes()
                ow.writeframes(data)
    return total_frames


def probe_media(path: Path) -> str:
    return subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration,size:stream=codec_type,width,height,r_frame_rate,sample_rate,channels,nb_frames",
            "-of", "default=noprint_wrappers=1",
            str(path),
        ],
        text=True,
    ).strip()


def main():
    summary = json.loads((BASE / "parts_timeline_summary.json").read_text(encoding="utf-8"))

    # 1. Concat lossless faded video segments
    concat_txt = FINAL_DIR / "concat_video.txt"
    lines = []
    wav_paths = []
    for info in summary:
        pid = info["part_id"]
        v = PARTS_DIR / pid / "out" / "master_video_faded.mp4"
        a = PARTS_DIR / pid / "out" / "memorial_audio.wav"
        assert v.is_file(), f"Missing video: {v}"
        assert a.is_file(), f"Missing audio: {a}"
        lines.append(f"file '{v.as_posix()}'")
        wav_paths.append(a)
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    master_video = FINAL_DIR / "master_video.mp4"
    print("Concatenating 7 parts -> master_video.mp4...", flush=True)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(master_video)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 2. Sample-exact WAV concat
    master_audio = FINAL_DIR / "master_audio.wav"
    tot_samples = concat_wavs_exact(wav_paths, master_audio)
    print(f"Concatenated master_audio.wav: {tot_samples} samples ({tot_samples / 24000:.3f}s)", flush=True)

    # 3. Mux master_with_voice.mp4
    master_voiced = FINAL_DIR / "master_with_voice.mp4"
    print("Muxing audio + video -> master_with_voice.mp4...", flush=True)
    mux_voice(master_video, master_audio, master_voiced)

    # 4. Burn Vietnamese subtitles -> master_subtitled.mp4 (ZERO corner overlays)
    master_srt = FINAL_DIR / "master_subtitles_vi.srt"
    master_sub = FINAL_DIR / "master_subtitled.mp4"
    print("Burning Vietnamese subtitles -> master_subtitled.mp4...", flush=True)
    burn_subtitles(
        master_voiced,
        master_srt,
        master_sub,
        width=1920,
        height=1080,
        crf=18,
        preset="medium",
        master_overlays=None,
        fps=Fraction(24, 1),
    )

    print("\n=== FINAL PROBE ===")
    for p in [master_video, master_voiced, master_sub]:
        print(f"--- {p.name} ---")
        print(probe_media(p))

    # 5. Extract 3 verification contact sheets across the 17-minute subtitled master
    dur_s = tot_samples / 24000.0
    spans = [
        ("final_00_06m.jpg", 0, 360),
        ("final_06_12m.jpg", 360, 360),
        ("final_12_17m.jpg", 720, max(60, int(dur_s - 720))),
    ]
    for fname, ss, t in spans:
        step = max(t / 30.0, 2.0)
        out_jpg = AUDIT_DIR / fname
        subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(ss), "-t", str(t), "-i", str(master_sub),
                "-vf", f"fps=1/{step:.2f},scale=320:-1,tile=6x5",
                "-frames:v", "1", str(out_jpg),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("Audit sheet:", out_jpg)
    print("\nFINAL MASTER BUILD COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
