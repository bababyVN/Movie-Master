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
)

BASE = Path(r"F:\AME_caine_003")
POC = BASE / "tribute_poc"
FHD_DIR = POC / "fhd_sources"
SFX_DIR = BASE / "sfx"
MUSIC_DIR = POC / "music"

# Visuals strictly >=1920px FHD from The Dark Knight Trilogy universe (ZERO random movies!)
VIS = {
    "manor": BASE / "parts" / "part_01_batman" / "films" / "batman_begins_manor_burns_broll.mp4",      # 1920x800
    "fall": FHD_DIR / "batman_why_we_fall_fhd.mp4",                                                    # 1920x800
    "tdk": BASE / "parts" / "part_01_batman" / "films" / "tdk_tangerine_alfred.mp4",                 # 1920x1080
    "leaves": BASE / "parts" / "part_01_batman" / "films" / "tdkr_alfred_leaves_bruce.mp4",            # 1920x1080
    "tdkr_end": BASE / "parts" / "part_01_batman" / "films" / "tdkr_florence_cafe_ending.mp4",         # 1920x1080 (2.49 Mbps)
}
# Clean vocal-only L-Cut source (720p source ONLY used for isolated audio, NEVER visual frames!)
AUDIO_FLORENCE_DREAM = BASE / "parts" / "part_01_batman" / "films" / "tdkr_alfred_grave_florence.mp4"


def main():
    print("=== STAGE 1: Seamless 3-Act Music Score ===", flush=True)
    # 0->25s The Machine | 25->52s Valor is Dead (2.5s smooth blend!) | 625ms breath -> 52.625->90s Shattered Empire
    score_wav, beats = compose_multi_song_score(
        [
            {"path": MUSIC_DIR / "song1_the_machine.m4a", "start_s": 28.0, "duration_s": 27.5, "fade_in_ms": 600},
            {"path": MUSIC_DIR / "song2_valor_is_dead.m4a", "start_s": 30.0, "duration_s": 31.5, "crossfade_prev_ms": 2500, "fade_in_ms": 150},
            {"path": MUSIC_DIR / "song3_shattered_empire.m4a", "start_s": 62.0, "duration_s": 44.0, "pre_drop_breath_ms": 625, "fade_in_ms": 60, "fade_out_ms": 3500},
        ],
        POC / "score_3acts_v2.wav",
    )
    print(f"Score V2: {beats.duration_ms/1000:.2f}s | Tempo={beats.tempo_bpm} BPM | Drops={beats.drop_times_ms}", flush=True)

    # Timeline duration summary:
    # Act 1 (0 -> 25.0s): "Watch the world burn" + "Why do we fall, sir?"
    # Act 2 (25.0 -> 57.125s): "So we can learn to pick ourselves up" + "Won't bury you" + "Saving your life" + "Never."
    # Act 3 (57.125 -> 101.125s): Complete Florence Dream monologue over TDKR Batcave/Bat-Signal rebirth -> Sunlit Florence Cafe -> "Goodbye, Alfred."
    items: list[dict] = [
        # --- ACT 1: THE MACHINE (0.000 -> 25.000s) ---
        {"chapter": "act1_fall", "source_path": str(VIS["manor"]), "source_start_ms": 95000, "duration_s": 3.5, "audio_mode": "montage", "film": "Gotham Night"},
        # Continuous 16s vocal: "Some men aren't looking for anything logical..."
        {"chapter": "act1_fall", "source_path": str(VIS["manor"]), "source_start_ms": 100500, "duration_s": 4.25, "audio_mode": "source",
         "audio_source_path": str(VIS["tdk"]), "audio_source_start_ms": 64500, "film": "Manor Flames"},
        {"chapter": "act1_fall", "source_path": str(VIS["manor"]), "source_start_ms": 110500, "duration_s": 4.25, "audio_mode": "source",
         "audio_source_path": str(VIS["tdk"]), "audio_source_start_ms": 68750, "film": "Manor Burn"},
        {"chapter": "act1_fall", "source_path": str(VIS["tdk"]), "source_start_ms": 73000, "duration_s": 8.0, "audio_mode": "source", "film": "Alfred Warning"},
        # "Why do we fall, sir?" (pause & heartbreak)
        {"chapter": "act1_fall", "source_path": str(VIS["fall"]), "source_start_ms": 19500, "duration_s": 5.0, "audio_mode": "source", "film": "Why Do We Fall"},

        # --- ACT 2: VALOR IS DEAD (25.000 -> 57.125s) ---
        # "So that we can learn to pick ourselves up."
        {"chapter": "act2_watch", "source_path": str(VIS["fall"]), "source_start_ms": 24500, "duration_s": 3.5, "audio_mode": "source", "film": "Pick Ourselves Up"},
        # "I've sewn you up, I've set your bones, but I won't bury you. I've buried enough members of the Wayne family."
        {"chapter": "act2_watch", "source_path": str(VIS["leaves"]), "source_start_ms": 95000, "duration_s": 7.5, "audio_mode": "source", "film": "Wont Bury You"},
        # "...losing someone that I have cared for since I first heard his cries echo through this house. But it might also mean saving your life."
        {"chapter": "act2_watch", "source_path": str(VIS["leaves"]), "source_start_ms": 190500, "duration_s": 15.5, "audio_mode": "source", "film": "Saving Your Life"},
        # Tension pause -> "You still haven't given up on me?" -> Drop -> "Never."
        {"chapter": "act2_watch", "source_path": str(VIS["fall"]), "source_start_ms": 30400, "duration_s": 3.5, "audio_mode": "source", "film": "Given Up On Me"},
        {"chapter": "act2_drop", "source_path": str(VIS["fall"]), "source_start_ms": 33900, "duration_s": 2.125, "audio_mode": "source", "film": "NEVER"},

        # --- ACT 3: SHATTERED EMPIRE — FLORENCE DREAM -> REALITY (57.125 -> 101.125s) ---
        # Continuous 37s clean isolated Florence monologue (70.0s -> 107.0s = completes "...That you were happy."!)
        {"chapter": "act3_rebirth", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 205000, "duration_s": 6.0, "audio_mode": "source",
         "audio_source_path": str(AUDIO_FLORENCE_DREAM), "audio_source_start_ms": 70000, "film": "Batcave Waterfall"},
        {"chapter": "act3_rebirth", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 232000, "duration_s": 6.0, "audio_mode": "source",
         "audio_source_path": str(AUDIO_FLORENCE_DREAM), "audio_source_start_ms": 76000, "film": "Cave Flare"},
        {"chapter": "act3_rebirth", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 244000, "duration_s": 6.0, "audio_mode": "source",
         "audio_source_path": str(AUDIO_FLORENCE_DREAM), "audio_source_start_ms": 82000, "film": "Bat-Signal Dawn"},
        {"chapter": "act3_rebirth", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 227000, "duration_s": 7.0, "audio_mode": "source",
         "audio_source_path": str(AUDIO_FLORENCE_DREAM), "audio_source_start_ms": 88000, "film": "Florence Reading"},
        {"chapter": "act3_rebirth", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 260000, "duration_s": 12.0, "audio_mode": "source",
         "audio_source_path": str(AUDIO_FLORENCE_DREAM), "audio_source_start_ms": 95000, "film": "Alfred Sees Bruce"},
        # Resolution nod + "Goodbye, Alfred."
        {"chapter": "act3_ending", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 272000, "duration_s": 4.0, "audio_mode": "montage", "film": "Florence Peace Nod"},
        {"chapter": "act3_ending", "source_path": str(VIS["tdkr_end"]), "source_start_ms": 276000, "duration_s": 3.0, "audio_mode": "source",
         "audio_source_path": str(VIS["leaves"]), "audio_source_start_ms": 214500, "film": "Goodbye Alfred"},
    ]

    tl = build_scripted_memorial_timeline(items, fps="24", width=1920, height=1080)
    tl.save(POC / "timeline_fhd_v2.json")

    # Riser peaks ON transition boundaries (2.4s riser placed 2.2s BEFORE cut!), boom hits AT cut!
    sfx_events = [
        (0.0, SFX_DIR / "sub_boom.wav", -6.5),
        (22.8, SFX_DIR / "cinematic_riser.wav", -9.0),
        (25.0, SFX_DIR / "sub_boom.wav", -7.5),
        (54.9, SFX_DIR / "cinematic_riser.wav", -8.0),
        (57.125, SFX_DIR / "sub_boom.wav", -4.5),  # Shattered Empire climax drop on "NEVER."
    ]

    print("=== STAGE 2: Exporting Smooth Xfade & Isolated-Vocal CapCut Pack V2 ===", flush=True)
    pack = export_capcut_pack(
        tl,
        POC / "render_fhd_v2_tmp",
        POC / "capcut_pack_fhd_v2",
        music_path=score_wav,
        sfx_events=sfx_events,
        look="nolan_imax",
        scope_239=True,
        grain=0.25,
        smooth_transitions=True,
        isolate_vocals=True,
        fade_in_s=1.0,
        fade_out_s=2.0,
        settings=RenderSettings(fps=Fraction(24, 1), width=1920, height=1080, crf=16, preset="medium"),
        workers=6,
    )

    preview = Path(pack["preview_mp4"])
    audit_jpg = POC / "poc_fhd_v2_audit.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(preview), "-vf", "fps=0.4,scale=320:-1,tile=6x6", "-frames:v", "1", str(audit_jpg)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out_probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,bit_rate,nb_frames", "-of", "default=noprint_wrappers=1", str(preview)],
        text=True,
    ).strip().replace("\n", " ")
    print(f"FHD V2 COMPLETE: {preview} -> {out_probe}", flush=True)


if __name__ == "__main__":
    main()
