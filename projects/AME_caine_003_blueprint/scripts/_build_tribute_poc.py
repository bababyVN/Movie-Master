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
TR_DIR = BASE / "transcripts"
SFX_DIR = BASE / "sfx"
MUSIC_DIR = POC / "music"

FILMS = {
    "bat_manor": BASE / "parts" / "part_01_batman" / "films" / "batman_begins_manor_burns_broll.mp4",
    "bat_fall": BASE / "parts" / "part_01_batman" / "films" / "batman_why_we_fall.mp4",
    "tdk_tang": BASE / "parts" / "part_01_batman" / "films" / "tdk_tangerine_alfred.mp4",
    "tdkr_leaves": BASE / "parts" / "part_01_batman" / "films" / "tdkr_alfred_leaves_bruce.mp4",
    "tdkr_grave": BASE / "parts" / "part_01_batman" / "films" / "tdkr_wayne_grave_crying.mp4",
    "tdkr_florence": BASE / "parts" / "part_01_batman" / "films" / "tdkr_florence_cafe_ending.mp4",
    "inter_saturn": BASE / "parts" / "part_02_interstellar" / "films" / "interstellar_endurance_saturn_broll.mp4",
    "inter_poem": BASE / "parts" / "part_00_hook" / "films" / "interstellar_dylan_thomas.mp4",
    "inter_plana": BASE / "parts" / "part_02_interstellar" / "films" / "interstellar_brand_plan_a.mp4",
    "inc_paris": BASE / "parts" / "part_03_inception" / "films" / "inception_miles_cobb_paris.mp4",
    "inc_fold": BASE / "parts" / "part_03_inception" / "films" / "inception_paris_folding_broll.mp4",
    "inc_end": BASE / "parts" / "part_03_inception" / "films" / "inception_ending_airport_home.mp4",
    "pres_3acts": BASE / "parts" / "part_04_prestige" / "films" / "prestige_three_acts_cutter.mp4",
    "tenet_lunch": BASE / "parts" / "part_05_tenet" / "films" / "tenet_crosby_lunch_goodbye.mp4",
}


def qframe_ms(ms: int, fps: int = 24) -> float:
    frames = max(6, int(round(ms * fps / 1000.0)))
    return frames / float(fps)


def main():
    # 1. Compose 3-Song Score: Tech Noir -> Defeated Kingdom -> Audio Drop -> Dramatic Build-Up
    print("=== STAGE 1: Composing & Analyzing 3-Act Tribute Score ===", flush=True)
    score_wav, beats = compose_multi_song_score(
        [
            {
                "path": MUSIC_DIR / "song1_the_machine.m4a",
                "start_s": 28.0,
                "duration_s": 26.0,
                "fade_in_ms": 400,
            },
            {
                "path": MUSIC_DIR / "song2_valor_is_dead.m4a",
                "start_s": 30.0,
                "duration_s": 24.5,
                "crossfade_prev_ms": 1500,
                "fade_in_ms": 100,
            },
            {
                "path": MUSIC_DIR / "song3_shattered_empire.m4a",
                "start_s": 65.0,
                "duration_s": 32.0,
                "pre_drop_breath_ms": 625,
                "fade_in_ms": 40,
                "fade_out_ms": 2500,
            },
        ],
        POC / "score_3acts.wav",
    )
    print(f"Score: {beats.duration_ms/1000:.2f}s | Est. Tempo={beats.tempo_bpm} BPM | Beats={len(beats.beat_times_ms)} | Downbeats={len(beats.downbeats_ms)} | Drops={beats.drop_times_ms}", flush=True)
    (POC / "beat_analysis.json").write_text(json.dumps({
        "duration_ms": beats.duration_ms,
        "tempo_bpm": beats.tempo_bpm,
        "beat_count": len(beats.beat_times_ms),
        "downbeats_ms": beats.downbeats_ms[:25],
        "drop_times_ms": beats.drop_times_ms,
    }, indent=2), encoding="utf-8")

    # 2. Index Camera Shots + Optical Flow Motion + Speech Overlap via PySceneDetect & OpenCV
    print("=== STAGE 2: Indexing Film Camera Shots & Optical Flow ===", flush=True)
    clean_broll_sources = [
        FILMS["bat_manor"],
        FILMS["tdkr_grave"],
        FILMS["inter_saturn"],
        FILMS["inc_fold"],
        FILMS["pres_3acts"],
        FILMS["tenet_lunch"],
    ]
    shot_index = index_film_shots(
        clean_broll_sources,
        POC / "shots_cache",
        transcript_dir=TR_DIR,
        min_shot_ms=800,
        content_threshold=27.0,
    )
    total_shots = sum(len(v) for v in shot_index.values())
    clean_broll = sum(1 for vs in shot_index.values() for s in vs if not s["lip_flap_risk"] and s["mean_luma"] >= 16.0)
    print(f"Indexed {total_shots} single camera shots across {len(shot_index)} clips ({clean_broll} clean non-lip-flap shots).", flush=True)

    # 3. Snap Act-3 rapid montage cut points to detected Downbeats / Beats
    # Act 3 starts right after 26 + 24.5 - 1.5 + 0.625 = 49.625s -> let dialogue echo run ~49.625s..74.0s
    act3_target_cuts = [50000, 51400, 52800, 54300, 55700, 57200, 58600, 60100, 61600, 63100, 64600, 66100, 67600]
    snapped_act3 = quantize_cuts_to_beats(act3_target_cuts, beats.beat_times_ms, tolerance_ms=280, min_gap_ms=850, fps=Fraction(24, 1))
    print("Act-3 beat-snapped timestamps (ms):", snapped_act3, flush=True)

    # Compute exact slot durations for Act-3 rapid visual montage from snapped beat points
    act3_durs = [qframe_ms(b - a) for a, b in zip(snapped_act3[:-1], snapped_act3[1:])]
    slots = [
        {"duration_s": d, "target_energy": 0.45 + 0.45 * (k / max(1, len(act3_durs) - 1))}
        for k, d in enumerate(act3_durs)
    ]
    # Pick high-energy non-lip-flap shots automatically with optical-flow continuity!
    auto_broll = match_broll_to_beat_slots(shot_index, slots, min_luma=18.0, avoid_lip_flap=True)

    # 4. Assemble Beat-Synced 3-Act Tribute Timeline (0% Narrator AI)
    items: list[dict] = []
    # --- ACT 1: SONG #1 Emotional Tech Noir - The Machine (0 -> 25.0s) ---
    items.append({"chapter": "act1_noir", "source_path": str(FILMS["bat_manor"]), "source_start_ms": 95000, "duration_s": 3.5, "audio_mode": "montage", "film": "Tech Noir Open"})
    # L-Cut: "Some men aren't looking for anything logical..." over burning Manor + Gotham
    items.append({"chapter": "act1_noir", "source_path": str(FILMS["bat_manor"]), "source_start_ms": 100500, "duration_s": 4.0, "audio_mode": "source",
                  "audio_source_path": str(FILMS["tdk_tang"]), "audio_source_start_ms": 64500, "film": "TDK L-Cut"})
    items.append({"chapter": "act1_noir", "source_path": str(FILMS["bat_manor"]), "source_start_ms": 110500, "duration_s": 4.0, "audio_mode": "source",
                  "audio_source_path": str(FILMS["tdk_tang"]), "audio_source_start_ms": 68500, "film": "TDK L-Cut"})
    items.append({"chapter": "act1_noir", "source_path": str(FILMS["tdk_tang"]), "source_start_ms": 72500, "duration_s": 8.0, "audio_mode": "source", "film": "The Dark Knight"})
    # "Why do we fall?" beat
    items.append({"chapter": "act1_noir", "source_path": str(FILMS["bat_fall"]), "source_start_ms": 23850, "duration_s": 5.5, "audio_mode": "source", "film": "Batman Begins"})

    # --- ACT 2: SONG #2 Defeated Kingdom - Valor is Dead (25.0s -> 49.625s) ---
    # L-Cut: "So that we can learn to pick ourselves up" over Wayne graves
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS["tdkr_grave"]), "source_start_ms": 0, "duration_s": 3.25, "audio_mode": "source",
                  "audio_source_path": str(FILMS["bat_fall"]), "audio_source_start_ms": 28350, "film": "Grave L-Cut"})
    # "I've buried enough members of the Wayne family"
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS["tdkr_leaves"]), "source_start_ms": 97000, "duration_s": 5.25, "audio_mode": "source", "film": "TDKR"})
    # "Come back to reality..." across folding Paris & Saturn
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS["inc_fold"]), "source_start_ms": 64000, "duration_s": 4.5, "audio_mode": "source",
                  "audio_source_path": str(FILMS["inc_paris"]), "audio_source_start_ms": 108500, "film": "Inception L-Cut"})
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS["inc_paris"]), "source_start_ms": 113000, "duration_s": 6.0, "audio_mode": "source", "film": "Inception"})
    # "You still haven't given up on me?" + sudden Pre-Drop Audio Pause -> "Never."
    items.append({"chapter": "act2_defeated", "source_path": str(FILMS["bat_fall"]), "source_start_ms": 34000, "duration_s": 3.5, "audio_mode": "source", "film": "Batman Begins"})
    items.append({"chapter": "act2_drop", "source_path": str(FILMS["bat_fall"]), "source_start_ms": 37600, "duration_s": 2.125, "audio_mode": "source", "film": "NEVER Drop"})

    # --- ACT 3: SONG #3 Shattered Empire Climax (49.625s -> ~76.5s) ---
    # Dylan Thomas Rage over high-energy Beat-Synced Auto-Indexed Shots!
    a3_audio_cursor = 32800  # interstellar_dylan_thomas poem start
    a3_audio_end = 64000
    for idx, sh in enumerate(auto_broll):
        d = sh["duration_s"]
        if a3_audio_cursor + int(round(d * 1000)) <= a3_audio_end:
            items.append({
                "chapter": "act3_empire",
                "source_path": sh["source_path"],
                "source_start_ms": sh["source_start_ms"],
                "duration_s": d,
                "audio_mode": "source",
                "audio_source_path": str(FILMS["inter_poem"]),
                "audio_source_start_ms": a3_audio_cursor,
                "film": f"Beat-Sync Shot ({sh['motion_dir']})",
            })
            a3_audio_cursor += int(round(d * 1000))
        else:
            items.append({
                "chapter": "act3_empire",
                "source_path": sh["source_path"],
                "source_start_ms": sh["source_start_ms"],
                "duration_s": d,
                "audio_mode": "montage",
                "film": f"Beat-Sync Climax ({sh['motion_dir']})",
            })

    # Resolution: "The part we call the prestige" + Florence sunlit nod + "Goodbye, Sir Michael."
    items.append({"chapter": "act3_outro", "source_path": str(FILMS["pres_3acts"]), "source_start_ms": 117500, "duration_s": 5.5, "audio_mode": "source", "film": "The Prestige"})
    items.append({"chapter": "act3_outro", "source_path": str(FILMS["tdkr_florence"]), "source_start_ms": 265000, "duration_s": 5.0, "audio_mode": "montage", "film": "Florence Smile"})
    items.append({"chapter": "act3_outro", "source_path": str(FILMS["tdkr_florence"]), "source_start_ms": 270000, "duration_s": 2.5, "audio_mode": "source",
                  "audio_source_path": str(FILMS["tenet_lunch"]), "audio_source_start_ms": 170500, "film": "Goodbye L-Cut"})

    tl = build_scripted_memorial_timeline(items, fps="24", width=1920, height=1080)
    tl.save(POC / "timeline_poc.json")

    sfx_events = [
        (0.0, SFX_DIR / "sub_boom.wav", -6.0),
        (25.0, SFX_DIR / "cinematic_riser.wav", -8.0),
        (49.625, SFX_DIR / "sub_boom.wav", -4.5),  # Hard hit right on Shattered Empire Act 3 drop!
    ]

    print("=== STAGE 4: Rendering Unified Teal&Amber 2.39:1 CapCut Export Pack ===", flush=True)
    pack = export_capcut_pack(
        tl,
        POC / "render_tmp",
        POC / "capcut_pack",
        music_path=score_wav,
        sfx_events=sfx_events,
        look="teal_amber",
        scope_239=True,
        grain=0.35,
        settings=RenderSettings(fps=Fraction(24, 1), width=1920, height=1080, crf=18, preset="medium"),
        workers=6,
    )

    # Extract 1fps visual contact sheet from final graded preview
    preview = Path(pack["preview_mp4"])
    audit_jpg = POC / "poc_audit_1fps.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(preview), "-vf", "fps=0.5,scale=320:-1,tile=6x6", "-frames:v", "1", str(audit_jpg)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"POC COMPLETE: {preview} ({tl.total_frames} frames = {tl.total_frames/24:.2f}s)", flush=True)
    print("Audit sheet:", audit_jpg, flush=True)


if __name__ == "__main__":
    main()
