"""Render all 7 parts of Bản 1 (Memorial 20m FHD) with smooth xfade, nolan_imax 2.39:1 grade, vocal-isolated stems, and concatenate + burn subtitles."""
from __future__ import annotations

import json
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.render import RenderSettings, burn_subtitles, mux_voice, render_timeline
from movie_editor.timeline import Timeline, TimelineClip
from movie_editor.tribute import (
    apply_cinema_look,
    assemble_tribute_stems,
    stitch_smooth_video,
)

BASE = Path(r"F:\AME_caine_003")
OUT_ROOT = BASE / "final_20m_fhd"


def _add_fade(in_mp4: Path, out_mp4: Path, dur_s: float, fi: float, fo: float) -> Path:
    fades = []
    if fi > 0:
        fades.append(f"fade=t=in:st=0:d={fi:.3f}")
    if fo > 0:
        fades.append(f"fade=t=out:st={max(0.0, dur_s - fo):.3f}:d={fo:.3f}")
    if not fades:
        return in_mp4
    fades.append("format=yuv420p")
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(in_mp4), "-vf", ",".join(fades),
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-bf", "0", "-pix_fmt", "yuv420p", "-an", str(out_mp4)
    ], check=True)
    return out_mp4


def _make_part_sheet(mp4_path: Path, out_jpg: Path, dur_s: float) -> None:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    step = max(dur_s / 20.0, 2.0)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(mp4_path),
        "-vf", f"fps=1/{step:.3f},scale=320:-1,tile=5x4",
        "-frames:v", "1", str(out_jpg)
    ], check=True)


def main() -> None:
    summary = json.loads((OUT_ROOT / "summary.json").read_text(encoding="utf-8"))
    parts = summary["parts"]
    settings = RenderSettings(fps=Fraction(24, 1), width=1920, height=1080, crf=17, preset="medium")

    part_mp4s: list[Path] = []
    part_wavs: list[Path] = []
    n_parts = len(parts)

    for idx, pmeta in enumerate(parts):
        pid = pmeta["part_id"]
        p_dir = OUT_ROOT / "parts" / pid
        final_part_mp4 = p_dir / f"{pid}_fhd.mp4"
        final_part_wav = p_dir / "stems" / "master_mix.wav"

        if final_part_mp4.is_file() and final_part_wav.is_file() and final_part_mp4.stat().st_size > 1_000_000:
            print(f"[SKIP] {pid} already rendered ({final_part_mp4.name})", flush=True)
            part_mp4s.append(final_part_mp4)
            part_wavs.append(final_part_wav)
            continue

        tl = Timeline.load(p_dir)
        nmap_raw = json.loads((p_dir / "narr_map.json").read_text(encoding="utf-8"))
        nmap = {int(k): Path(v) for k, v in nmap_raw.items()}
        sfx_raw = json.loads((p_dir / "sfx.json").read_text(encoding="utf-8"))
        sfx_ev = [(float(t), Path(s), float(db)) for t, s, db in sfx_raw]

        print(f"\n=== RENDERING BẢN 1 {pid} ({len(tl.clips)} clips, {pmeta['duration_s']:.2f}s) ===", flush=True)

        # Build overlap-extended timeline so smooth dissolves never shift timestamps
        n = len(tl.clips)
        fps_val = 24.0
        trans: list[tuple[str, float]] = []
        ext_clips: list[TimelineClip] = []
        cursor = 0
        for i in range(n - 1):
            ca, cb = tl.clips[i], tl.clips[i + 1]
            if (ca.frames / fps_val) < 1.65 and (cb.frames / fps_val) < 1.65:
                trans.append(("cut", 0.0))
            else:
                trans.append(("dissolve", 0.375))
        for i, c in enumerate(tl.clips):
            extra_f = int(round(trans[i][1] * fps_val)) if (i < n - 1 and trans[i][0] != "cut") else 0
            span_f = c.frames + extra_f
            ext_clips.append(TimelineClip(
                clip_id=c.clip_id, filename=c.filename, chapter=c.chapter,
                start_frame=cursor, end_frame=cursor + span_f, narration=c.narration,
                source_path=c.source_path, source_start_ms=c.source_start_ms, status=c.status,
                film=c.film, audio_mode=c.audio_mode, audio_gain_db=c.audio_gain_db,
                audio_source_path=c.audio_source_path, audio_source_start_ms=c.audio_source_start_ms,
                micro_zoom=c.micro_zoom, overlays=c.overlays,
            ))
            cursor += span_f

        render_tl = Timeline(fps=tl.fps, width=1920, height=1080, total_frames=cursor, clips=ext_clips)
        render_tmp = p_dir / "render_tmp"
        render_timeline(render_tl, render_tmp, settings, workers=6)

        stitched_mp4 = p_dir / "stitched_raw.mp4"
        stitch_smooth_video(tl, render_tmp / "clips", stitched_mp4, transitions=trans, settings=settings)

        graded_mp4 = p_dir / "graded.mp4"
        apply_cinema_look(stitched_mp4, graded_mp4, look="nolan_imax", scope_239=True, crf=17, preset="medium", width=1920, height=1080)

        fi = 0.8 if idx == 0 else 0.35
        fo = 1.6 if idx == n_parts - 1 else 0.35
        faded_mp4 = _add_fade(graded_mp4, p_dir / "faded.mp4", pmeta["duration_s"], fi, fo)

        # Assemble stems with score separation + smooth 700ms ramps
        stems = assemble_tribute_stems(
            tl, p_dir / "stems",
            music_path=Path(pmeta["score_wav"]),
            sfx_events=sfx_ev,
            narrator_sources=nmap,
            music_source_db=-8.5,
            music_narrator_db=-10.5,
            music_pause_db=-4.5,
            ramp_ms=700,
            isolate_vocals=True,
        )
        mux_voice(faded_mp4, Path(stems["master_mix"]), final_part_mp4)
        _make_part_sheet(final_part_mp4, OUT_ROOT / "audit" / f"{pid}_sheet.jpg", pmeta["duration_s"])
        part_mp4s.append(final_part_mp4)
        part_wavs.append(Path(stems["master_mix"]))
        print(f"Finished {pid} -> {final_part_mp4}", flush=True)

    # Concatenate all 7 video parts (video stream-copy + lossless merged 24kHz stereo WAV -> mux!)
    cat_list = OUT_ROOT / "concat_video.txt"
    cat_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in part_mp4s) + "\n", encoding="utf-8")
    merged_video_only = OUT_ROOT / "master_video_only.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(cat_list), "-c:v", "copy", "-an", str(merged_video_only)
    ], check=True)

    merged_wav = OUT_ROOT / "master_audio_24k.wav"
    with wave.open(str(merged_wav), "wb") as w_out:
        w_out.setnchannels(2)
        w_out.setsampwidth(2)
        w_out.setframerate(24000)
        for wp in part_wavs:
            with wave.open(str(wp), "rb") as wi:
                w_out.writeframes(wi.readframes(wi.getnframes()))

    master_no_sub = OUT_ROOT / "master_with_voice_fhd.mp4"
    mux_voice(merged_video_only, merged_wav, master_no_sub)

    master_sub = OUT_ROOT / "master_subtitled_fhd.mp4"
    burn_subtitles(
        master_no_sub,
        OUT_ROOT / "master_subtitles_vi.srt",
        master_sub,
        width=1920,
        height=1080,
        crf=17,
        preset="medium",
        master_overlays=None,
        fps=Fraction(24, 1),
    )
    print(f"\nBAN 1 MEMORIAL 20M FHD READY:\n  No-sub: {master_no_sub}\n  Subbed: {master_sub}", flush=True)


if __name__ == "__main__":
    main()
