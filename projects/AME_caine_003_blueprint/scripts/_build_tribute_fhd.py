import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import build_scripted_memorial_timeline
from movie_editor.render import RenderSettings
from movie_editor.tribute import (
    compose_multi_song_score,
    export_capcut_pack,
    index_film_shots,
    match_broll_to_beat_slots,
    quantize_cuts_to_beats,
)

BASE = Path(r"F:\AME_caine_003")
POC = BASE / "tribute_poc"
FHD_DIR = POC / "fhd_sources"
TR_DIR = BASE / "transcripts"
SFX_DIR = BASE / "sfx"
MUSIC_DIR = POC / "music"

# STRICTLY >=1920px NATIVE FHD / 4K SOURCES ONLY
FILMS_FHD = {
    "bat_manor": BASE / "parts" / "part_01_batman" / "films" / "batman_begins_manor_burns_broll.mp4",       # 1920x800
    "bat_fall": FHD_DIR / "batman_why_we_fall_fhd.mp4",                                                     # 1920x800
    "tdk_tang": BASE / "parts" / "part_01_batman" / "films" / "tdk_tangerine_alfred.mp4",                 # 1920x1080
    "tdkr_leaves": BASE / "parts" / "part_01_batman" / "films" / "tdkr_alfred_leaves_bruce.mp4",            # 1920x1080
    "tdkr_florence": BASE / "parts" / "part_01_batman" / "films" / "tdkr_florence_cafe_ending.mp4",         # 1920x1080 (2.49 Mbps)
    "inter_saturn": BASE / "parts" / "part_02_interstellar" / "films" / "interstellar_endurance_saturn_broll.mp4",  # 1920x1080
    "inter_poem": FHD_DIR / "interstellar_dylan_thomas_fhd.mp4",                                            # 3840x2160 (4K, 22.4 Mbps!)
    "inc_paris": BASE / "parts" / "part_03_inception" / "films" / "inception_miles_cobb_paris.mp4",         # 1920x800
    "inc_fold": BASE / "parts" / "part_03_inception" / "films" / "inception_paris_folding_broll.mp4",       # 1920x1080 (3.33 Mbps)
    "inc_end": BASE / "parts" / "part_03_inception" / "films" / "inception_ending_airport_home.mp4",        # 1920x1080
    "pres_angier": BASE / "parts" / "part_04_prestige" / "films" / "prestige_cutter_angier_talk.mp4",       # 1920x1080 (3.28 Mbps)
    "tenet_lunch": BASE / "parts" / "part_05_tenet" / "films" / "tenet_crosby_lunch_goodbye.mp4",           # 1920x1072
}


def qframe_ms(ms: int, fps: int = 24) -> float:
    return max(6, int(round(ms * fps / 1000.0))) / float(fps)


def main():
    # Assert every single source in FILMS_FHD is >= 1920px wide
    print("=== SOURCE RESOLUTION AUDIT (REQUIRE width >= 1920) ===", flush=True)
    for k, p in FILMS_FHD.items():
        first_line = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(p)],
            text=True,
        ).strip().splitlines()[0]
        w_s, h_s = first_line.split("x")[:2]
        w, h = int(w_s), int(h_s)
        assert w >= 1920, f"Sub-FHD source rejected: {p.name} ({w}x{h})"
        print(f"  OK {k:15s}: {w}x{h} ({p.name})", flush=True)

    # 1. Reuse or verify 81.62s 3-act beat-synced score
    score_wav, beats = compose_multi_song_score(
        [
            {"path": MUSIC_DIR / "song1_the_machine.m4a", "start_s": 28.0, "duration_s": 26.0, "fade_in_ms": 400},
            {"path": MUSIC_DIR / "song2_valor_is_dead.m4a", "start_s": 30.0, "duration_s": 24.5, "crossfade_prev_ms": 1500, "fade_in_ms": 100},
            {"path": MUSIC_DIR / "song3_shattered_empire.m4a", "start_s": 65.0, "duration_s": 32.0, "pre_drop_breath_ms": 625, "fade_in_ms": 40, "fade_out_ms": 2500},
        ],
        POC / "score_3acts.wav",
    )

    # 2. Index shots strictly from clean >=1920px FHD/4K B-roll sources (reusing shots_cache)
    clean_broll = [
        FILMS_FHD["bat_manor"],
        FILMS_FHD["inter_saturn"],
        FILMS_FHD["inter_poem"],
        FILMS_FHD["inc_fold"],
        FILMS_FHD["pres_angier"],
        FILMS_FHD["tenet_lunch"],
    ]
    shot_index = index_film_shots(
        clean_broll, POC / "shots_cache", transcript_dir=TR_DIR, min_shot_ms=800, content_threshold=27.0
    )

    act3_target_cuts = [50000, 51400, 52800, 54300, 55700, 57200, 58600, 60100, 61600, 63100, 64600, 66100, 67600]
    snapped_act3 = quantize_cuts_to_beats(act3_target_cuts, beats.beat_times_ms, tolerance_ms=280, min_gap_ms=850, fps=Fraction(24, 1))
    act3_durs = [qframe_ms(b - a) for a, b in zip(snapped_act3[:-1], snapped_act3[1:])]
    slots = [
        {"duration_s": d, "target_energy": 0.45 + 0.45 * (k / max(1, len(act3_durs) - 1))}
        for k, d in enumerate(act3_durs)
    ]
    # STRICT FHD GATE: min_width=1920!
    auto_broll = match_broll_to_beat_slots(shot_index, slots, min_luma=18.0, min_width=1920, avoid_lip_flap=True)

    # 3. Assemble 100% Native FHD/4K 3-Act Beat-Sync Timeline
    items: list[dict] = []
    # --- ACT 1: The Machine (0 -> 25.0s) ---
    items.append({"chapter": "act1_noir", "source_path": str(FILMS_FHD["bat_manor"]), "source_start_ms": 95000, "duration_s": 3.5, "audio_mode": "montage", "film": "Tech Noir Open"})
    items.append({"chapter": "act1_noir", "source_path": str(FILMS_FHD["bat_manor"]), "source_start_ms": 100500, "duration_s": 4.0, "audio_mode": "source",
                  "audio_source_path": str(FILMS_FHD["tdk_tang"]), "audio_source_start_ms": 64500, "film": "TDK L-Cut"})
    items.append({"chapter": "act1_noir", "source_path": str(FILMS_FHD["bat_manor"]), "source_start_ms": 110500, "duration_s": 4.0, "audio_mode": "source",
                  "audio_source_path": str(FILMS_FHD["tdk_tang"]), "audio_source_start_ms": 68500, "film": "TDK L-Cut"})
    items.append({"chapter": "act1_noir", "source_path": str(FILMS_FHD["tdk_tang"]), "source_start_ms": 72500, "duration_s": 8.0, "audio_mode": "source", "film": "The Dark Knight"})
    # Upgraded 1920x800 "Why do we fall?" (19.6s -> 23.0s, plus pause look)
    items.append({"chapter": "act1_noir", "source_path": str(FILMS_FHD["bat_fall"]), "source_start_ms": 19500, "duration_s": 5.5, "audio_mode": "source", "film": "Batman Begins FHD"})

    # --- ACT 2: Valor is Dead (25.0s -> 49.625s) ---
    # L-Cut: "So that we can learn to pick ourselves up" (24.5s in bat_fall FHD) over clean 4K Saturn orbit!
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS_FHD["inter_poem"]), "source_start_ms": 0, "duration_s": 3.25, "audio_mode": "source",
                  "audio_source_path": str(FILMS_FHD["bat_fall"]), "audio_source_start_ms": 24500, "film": "FHD L-Cut"})
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS_FHD["tdkr_leaves"]), "source_start_ms": 97000, "duration_s": 5.25, "audio_mode": "source", "film": "TDKR FHD"})
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS_FHD["inc_fold"]), "source_start_ms": 64000, "duration_s": 4.5, "audio_mode": "source",
                  "audio_source_path": str(FILMS_FHD["inc_paris"]), "audio_source_start_ms": 108500, "film": "Inception FHD L-Cut"})
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS_FHD["inc_paris"]), "source_start_ms": 113000, "duration_s": 6.0, "audio_mode": "source", "film": "Inception FHD"})
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS_FHD["bat_fall"]), "source_start_ms": 30400, "duration_s": 3.5, "audio_mode": "source", "film": "Batman Begins FHD"})
    items.append({"chapter": "act2_drop", "source_path": str(FILMS_FHD["bat_fall"]), "source_start_ms": 33900, "duration_s": 2.125, "audio_mode": "source", "film": "NEVER Drop FHD"})

    # --- ACT 3: Shattered Empire 4K/FHD Climax (49.625s -> ~80.25s) ---
    # 4K Interstellar poem runs 36.20s -> 67.00s cleanly across auto-picked >=1920px shots!
    a3_audio_cursor = 36200
    a3_audio_end = 67000
    for sh in auto_broll:
        d = sh["duration_s"]
        if a3_audio_cursor + int(round(d * 1000)) <= a3_audio_end:
            items.append({
                "chapter": "act3_empire",
                "source_path": sh["source_path"],
                "source_start_ms": sh["source_start_ms"],
                "duration_s": d,
                "audio_mode": "source",
                "audio_source_path": str(FILMS_FHD["inter_poem"]),
                "audio_source_start_ms": a3_audio_cursor,
                "film": f"FHD Beat-Sync ({sh['motion_dir']})",
            })
            a3_audio_cursor += int(round(d * 1000))
        else:
            items.append({
                "chapter": "act3_empire",
                "source_path": sh["source_path"],
                "source_start_ms": sh["source_start_ms"],
                "duration_s": d,
                "audio_mode": "montage",
                "film": f"FHD Beat-Sync Climax ({sh['motion_dir']})",
            })

    # Clean 1920x1080 3.28Mbps Prestige + 1920x1080 2.49Mbps Florence + Tenet Goodbye
    items.append({"chapter": "act3_outro", "source_path": str(FILMS_FHD["pres_angier"]), "source_start_ms": 196500, "duration_s": 5.5, "audio_mode": "source", "film": "The Prestige 1080p"})
    items.append({"chapter": "act3_outro", "source_path": str(FILMS_FHD["tdkr_florence"]), "source_start_ms": 265000, "duration_s": 5.0, "audio_mode": "montage", "film": "Florence 1080p"})
    items.append({"chapter": "act3_outro", "source_path": str(FILMS_FHD["tdkr_florence"]), "source_start_ms": 270000, "duration_s": 2.5, "audio_mode": "source",
                  "audio_source_path": str(FILMS_FHD["tenet_lunch"]), "audio_source_start_ms": 170500, "film": "Tenet Goodbye FHD"})

    tl = build_scripted_memorial_timeline(items, fps="24", width=1920, height=1080)
    tl.save(POC / "timeline_fhd.json")

    sfx_events = [
        (0.0, SFX_DIR / "sub_boom.wav", -6.0),
        (25.0, SFX_DIR / "cinematic_riser.wav", -8.0),
        (49.625, SFX_DIR / "sub_boom.wav", -4.5),
    ]

    print("=== RENDERING STRICT FHD CAPCUT PACK (CRF=16) ===", flush=True)
    pack = export_capcut_pack(
        tl,
        POC / "render_fhd_tmp",
        POC / "capcut_pack_fhd",
        music_path=score_wav,
        sfx_events=sfx_events,
        look="teal_amber",
        scope_239=True,
        grain=0.30,
        settings=RenderSettings(fps=Fraction(24, 1), width=1920, height=1080, crf=16, preset="medium"),
        workers=6,
    )

    preview = Path(pack["preview_mp4"])
    audit_jpg = POC / "poc_fhd_audit.jpg"
    sample_1080 = POC / "poc_fhd_sample_1080p.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(preview), "-vf", "fps=0.5,scale=320:-1,tile=6x6", "-frames:v", "1", str(audit_jpg)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "56.0", "-i", str(preview), "-frames:v", "1", "-q:v", "2", str(sample_1080)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out_probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,bit_rate,nb_frames", "-of", "default=noprint_wrappers=1", str(preview)],
        text=True,
    ).strip().replace("\n", " ")
    print(f"FHD POC COMPLETE: {preview} -> {out_probe}", flush=True)


if __name__ == "__main__":
    main()
