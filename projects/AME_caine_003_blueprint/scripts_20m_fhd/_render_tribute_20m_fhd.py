"""Render all 5 Acts of Bản 2 (Cinema Essay Tribute 20m FHD) -> unified CapCut 4-Stem Pack + YPP-safe & Subtitled masters."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import wave
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.render import RenderSettings, burn_subtitles, mux_voice
from movie_editor.timeline import Timeline
from movie_editor.tribute import export_capcut_pack

BASE = Path(r"F:\AME_caine_003")
OUT_ROOT = BASE / "tribute_20m_fhd"
SCORES_DIR = OUT_ROOT / "scores"
SFX_DIR = BASE / "sfx"


def _concat_wavs(wavs: list[Path], out_wav: Path) -> int:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tot = 0
    with wave.open(str(out_wav), "wb") as wo:
        for idx, wp in enumerate(wavs):
            with wave.open(str(wp), "rb") as wi:
                if idx == 0:
                    wo.setnchannels(wi.getnchannels())
                    wo.setsampwidth(wi.getnchannels() and wi.getsampwidth())
                    wo.setframerate(wi.getframerate())
                tot += wi.getnframes()
                wo.writeframes(wi.readframes(wi.getnframes()))
    return tot


def _make_sheet(mp4: Path, out_jpg: Path, dur_s: float, ss_s: float = 0.0) -> None:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    step = max(dur_s / 20.0, 2.0)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if ss_s > 0:
        cmd += ["-ss", f"{ss_s:.2f}", "-t", f"{dur_s:.2f}"]
    cmd += ["-i", str(mp4), "-vf", f"fps=1/{step:.3f},scale=320:-1,tile=5x4", "-frames:v", "1", str(out_jpg)]
    subprocess.run(cmd, check=True)


def main() -> None:
    summary = json.loads((OUT_ROOT / "summary.json").read_text(encoding="utf-8"))
    acts = summary["acts"]
    settings = RenderSettings(fps=Fraction(24, 1), width=1920, height=1080, crf=17, preset="medium")
    n_acts = len(acts)

    act_videos: list[Path] = []
    act_pack_dirs: list[Path] = []

    for idx, ameta in enumerate(acts):
        aid = ameta["act_id"]
        ad = OUT_ROOT / "acts" / aid
        pack_dir = ad / "capcut_pack"
        render_tmp = ad / "render_tmp"
        graded_vid = pack_dir / "tribute_video_graded.mp4"
        preview_vid = pack_dir / "tribute_preview_85pct.mp4"

        if graded_vid.is_file() and (pack_dir / "audio_stems" / "master_mix.wav").is_file() and graded_vid.stat().st_size > 1_000_000:
            print(f"[SKIP] {aid} already packaged", flush=True)
            act_videos.append(graded_vid)
            act_pack_dirs.append(pack_dir)
            continue

        tl = Timeline.load(ad)
        nmap = {int(k): Path(v) for k, v in json.loads((ad / "narr_map.json").read_text(encoding="utf-8")).items()}
        sfx_ev = [(float(t), SFX_DIR / name, float(db)) for t, name, db in json.loads((ad / "sfx.json").read_text(encoding="utf-8"))]

        print(f"\n=== PACKAGING BẢN 2 {aid} ({len(tl.clips)} clips, {ameta['duration_s']:.2f}s) ===", flush=True)
        export_capcut_pack(
            tl, render_tmp, pack_dir,
            music_path=SCORES_DIR / f"score_{aid}.wav",
            sfx_events=sfx_ev,
            narrator_sources=nmap,
            music_source_db=-8.5,
            music_narrator_db=-10.5,
            music_montage_db=-3.0,
            music_pause_db=-4.5,
            look="teal_amber",
            scope_239=True,
            smooth_transitions=True,
            isolate_vocals=True,
            fade_in_s=(0.8 if idx == 0 else 0.35),
            fade_out_s=(1.6 if idx == n_acts - 1 else 0.35),
            settings=settings,
            workers=6,
        )
        _make_sheet(preview_vid, OUT_ROOT / "audit" / f"{aid}_sheet.jpg", ameta["duration_s"])
        act_videos.append(graded_vid)
        act_pack_dirs.append(pack_dir)
        print(f"Packaged {aid} -> {pack_dir}", flush=True)

    # Merge into unified Full 20m CapCut PC Pack (`tribute_20m_fhd/capcut_pack`)
    full_pack = OUT_ROOT / "capcut_pack"
    clips_out = full_pack / "video_clips"
    stems_out = full_pack / "audio_stems"
    clips_out.mkdir(parents=True, exist_ok=True)
    stems_out.mkdir(parents=True, exist_ok=True)

    unified_edl = []
    global_idx = 0
    cum_offset_s = 0.0
    for aid_meta, pd in zip(acts, act_pack_dirs):
        edl = json.loads((pd / "capcut_edl.json").read_text(encoding="utf-8"))
        for row in edl:
            global_idx += 1
            src_clip = pd / "video_clips" / row["file"]
            new_name = f"{global_idx:04d}_{row['chapter']}.mp4"
            shutil.copy2(src_clip, clips_out / new_name)
            unified_edl.append({
                "clip_id": global_idx,
                "file": new_name,
                "chapter": row["chapter"],
                "start_s": round(cum_offset_s + row["start_s"], 3),
                "end_s": round(cum_offset_s + row["end_s"], 3),
                "audio_mode": row["audio_mode"],
                "film": row["film"],
            })
        cum_offset_s += float(aid_meta["duration_s"])

    for stem_fn in ("01_stem_dialogue.wav", "02_stem_music.wav", "03_stem_sfx.wav", "04_stem_essay_commentary.wav", "master_mix.wav"):
        n_samp = _concat_wavs([pd / "audio_stems" / stem_fn for pd in act_pack_dirs], stems_out / stem_fn)
        print(f"Unified {stem_fn}: {n_samp} samples ({n_samp / 24000:.3f}s)", flush=True)

    cat_txt = full_pack / "concat_acts.txt"
    cat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in act_videos) + "\n", encoding="utf-8")
    merged_video_only = full_pack / "tribute_video_graded.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(cat_txt), "-c:v", "copy", "-an", str(merged_video_only)
    ], check=True)

    ypp_master = OUT_ROOT / "tribute_20m_ypp_safe.mp4"
    mux_voice(merged_video_only, stems_out / "master_mix.wav", ypp_master)
    shutil.copy2(ypp_master, full_pack / "tribute_preview_85pct.mp4")

    sub_master = OUT_ROOT / "tribute_20m_subtitled.mp4"
    burn_subtitles(
        ypp_master,
        OUT_ROOT / "tribute_subtitles_vi.srt",
        sub_master,
        width=1920,
        height=1080,
        crf=17,
        preset="medium",
        master_overlays=None,
        fps=Fraction(24, 1),
    )

    (full_pack / "capcut_edl.json").write_text(json.dumps(unified_edl, indent=2), encoding="utf-8")
    guide = (
        "# CAPCUT PC IMPORT PACK — 20 PHUT FULL HD (4 STEMS YPP COMPLIANT)\n\n"
        f"- **Tong clip:** `{global_idx}` clips (`{cum_offset_s:.2f}s` @ 24fps, 100% `>=1920px`, `teal_amber`, `2.39:1` scope)\n"
        "- **Video Track 1:** Keo toan bo `video_clips/` (`0001..`) vao Track 1 tai `00:00:00`.\n"
        "- **Audio Tracks 1-4 (cung neo tai `00:00:00`):**\n"
        "  - `01_stem_dialogue.wav`: Thoai goc 5 phim (da loc sach nhac nen goc)\n"
        "  - `02_stem_music.wav`: Nhac nen 5 hoi lien mach (The Machine -> Valor is Dead -> Time -> Shattered Empire -> Daylight)\n"
        "  - `03_stem_sfx.wav`: Sub-bass booms & risers\n"
        "  - `04_stem_essay_commentary.wav`: Binh luan triet ly (~30% thoi luong, bat de dang YouTube YPP an toan hoac Mute 1 click de nghe 0% narrator!)\n"
    )
    (full_pack / "CAPCUT_IMPORT_GUIDE.md").write_text(guide, encoding="utf-8")
    print(f"\nBAN 2 TRIBUTE 20M FHD READY:\n  Pack: {full_pack}\n  YPP Safe: {ypp_master}\n  Subbed: {sub_master}", flush=True)


if __name__ == "__main__":
    main()
