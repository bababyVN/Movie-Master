"""Build and validate Bản 1: Memorial Documentary 20m Full HD (100% >=1920px, YPP Compliant, smooth xfade)."""
from __future__ import annotations

import json
import math
import sys
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import build_scripted_memorial_timeline
from movie_editor.render import RenderSettings
from movie_editor.timeline import Timeline, TimelineClip
from movie_editor.tribute import (
    apply_cinema_look,
    assemble_tribute_stems,
    audit_ypp_compliance,
    stitch_smooth_video,
)

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
EXP_DIR = BASE / "fhd_expanded"
FHD_POC_SRC = BASE / "tribute_poc" / "fhd_sources"
PLATES = BASE / "plates"
SCORES_20M = BASE / "scripts_20m_fhd" / "memorial_scores"
SFX_DIR = BASE / "sfx"
OUT_ROOT = BASE / "final_20m_fhd"

# Verified >= 1920px visuals + clean audio-only archive keys
FILMS = {
    # Visual-safe >= 1920px
    "inter_poem_4k": str(FHD_POC_SRC / "interstellar_dylan_thomas_fhd.mp4"),
    "inter_plana": str(PARTS_DIR / "part_02_interstellar" / "films" / "interstellar_brand_plan_a.mp4"),
    "inter_conf": str(PARTS_DIR / "part_02_interstellar" / "films" / "interstellar_brand_confession.mp4"),
    "inter_saturn": str(PARTS_DIR / "part_02_interstellar" / "films" / "interstellar_endurance_saturn_broll.mp4"),
    "inter_cooper": str(EXP_DIR / "interstellar_cooper_leaves_murph_fhd.mp4"),
    "inter_docking": str(EXP_DIR / "interstellar_docking_no_time_caution_fhd.mp4"),
    "inter_tesseract": str(EXP_DIR / "interstellar_tesseract_murph_fhd.mp4"),
    "bat_fall_fhd": str(FHD_POC_SRC / "batman_why_we_fall_fhd.mp4"),
    "bat_manor": str(PARTS_DIR / "part_01_batman" / "films" / "batman_begins_manor_burns_broll.mp4"),
    "bat_joker": str(EXP_DIR / "batman_joker_interrogation_fhd.mp4"),
    "bat_gordon": str(EXP_DIR / "batman_gordon_hero_ending_fhd.mp4"),
    "tdk_tang": str(PARTS_DIR / "part_01_batman" / "films" / "tdk_tangerine_alfred.mp4"),
    "tdkr_leaves": str(PARTS_DIR / "part_01_batman" / "films" / "tdkr_alfred_leaves_bruce.mp4"),
    "tdkr_monologue": str(EXP_DIR / "tdkr_alfred_florence_monologue_fhd.mp4"),
    "tdkr_florence": str(PARTS_DIR / "part_01_batman" / "films" / "tdkr_florence_cafe_ending.mp4"),
    "inc_paris": str(PARTS_DIR / "part_03_inception" / "films" / "inception_miles_cobb_paris.mp4"),
    "inc_fold": str(PARTS_DIR / "part_03_inception" / "films" / "inception_paris_folding_broll.mp4"),
    "inc_qa": str(PARTS_DIR / "part_03_inception" / "films" / "caine_inception_qa_2018.mp4"),
    "inc_end": str(PARTS_DIR / "part_03_inception" / "films" / "inception_ending_airport_home.mp4"),
    "inc_zerog": str(EXP_DIR / "inception_hallway_zero_g_fhd.mp4"),
    "pres_finale_4k": str(EXP_DIR / "prestige_borden_finale_fhd.mp4"),
    "pres_angier": str(PARTS_DIR / "part_04_prestige" / "films" / "prestige_cutter_angier_talk.mp4"),
    "tenet_lunch": str(PARTS_DIR / "part_05_tenet" / "films" / "tenet_crosby_lunch_goodbye.mp4"),
    "tenet_neil": str(EXP_DIR / "tenet_neil_goodbye_ending_fhd.mp4"),
    "plate_caine": str(PLATES / "caine_stage_16x9.jpg"),
    "plate_young": str(PLATES / "caine_young_16x9.jpg"),
    "plate_nolan": str(PLATES / "christopher_nolan_16x9.jpg"),
    "plate_topher": str(PLATES / "topher_grace_16x9.jpg"),
    "plate_hugh": str(PLATES / "hugh_jackman_16x9.jpg"),
    # Audio-only archival / 720p keys (NEVER used as video source_path!)
    "aud_bat_intv": str(PARTS_DIR / "part_01_batman" / "films" / "caine_nolan_batman_interview.mp4"),
    "aud_pres_3acts": str(PARTS_DIR / "part_04_prestige" / "films" / "prestige_three_acts_cutter.mp4"),
    "aud_trib_arch": str(PARTS_DIR / "part_05_tenet" / "films" / "caine_nolan_tribute_archive.mp4"),
}

VISUAL_FORBIDDEN = {"aud_bat_intv", "aud_pres_3acts", "aud_trib_arch"}


def q125(sec: float) -> float:
    return math.ceil(sec * 8.0) / 8.0


def distribute_shots(total_s: float, shots: list[tuple[str, int, float, bool]]) -> list[dict]:
    total_units = int(round(total_s * 8))
    weights = [w for _, _, w, _ in shots]
    w_sum = sum(weights)
    units = [max(16, int(round(total_units * w / w_sum))) for w in weights]
    diff = total_units - sum(units)
    idx = len(units) - 1
    while diff != 0:
        if diff > 0:
            units[idx] += 1
            diff -= 1
        elif units[idx] > 16:
            units[idx] -= 1
            diff += 1
        idx = (idx - 1) % len(units)
    out = []
    for (src_key, ss_ms, _, zoom), u in zip(shots, units):
        assert src_key not in VISUAL_FORBIDDEN, f"Forbidden sub-FHD visual key: {src_key}"
        out.append({
            "source_path": FILMS[src_key],
            "source_start_ms": ss_ms,
            "duration_s": u / 8.0,
            "micro_zoom": zoom,
        })
    return out


def add_narrator_block(
    items: list[dict],
    narr_map: dict[int, Path],
    chapter: str,
    narr_entry: dict,
    visual_shots: list[tuple[str, int, float, bool]],
) -> float:
    dur_s = q125(float(narr_entry["duration_s"]) + 0.04)
    shots = distribute_shots(dur_s, visual_shots)
    wav_p = Path(narr_entry["wav_path"])
    for si, sh in enumerate(shots):
        clip_idx = len(items) + 1
        narr_map[clip_idx] = wav_p
        items.append({
            "chapter": chapter,
            "source_path": sh["source_path"],
            "source_start_ms": sh["source_start_ms"],
            "duration_s": sh["duration_s"],
            "film": "Documentary B-Roll",
            "audio_mode": "narrator",
            "audio_gain_db": 0.0,
            "narration": narr_entry["text"] if si == 0 else "",
            "micro_zoom": sh["micro_zoom"],
        })
    return dur_s


def add_source_block(
    items: list[dict],
    chapter: str,
    film_label: str,
    audio_key: str,
    audio_start_ms: int,
    visual_slices: list[tuple[str, int, float, bool]],
    gain_db: float = 0.0,
) -> float:
    cur_a_ms = audio_start_ms
    tot = 0.0
    for vis_key, vis_ss_ms, dur_s, zoom in visual_slices:
        assert vis_key not in VISUAL_FORBIDDEN, f"Forbidden sub-FHD visual key: {vis_key}"
        d = q125(dur_s)
        items.append({
            "chapter": chapter,
            "source_path": FILMS[vis_key],
            "source_start_ms": vis_ss_ms,
            "duration_s": d,
            "film": film_label,
            "audio_mode": "source",
            "audio_gain_db": gain_db,
            "audio_source_path": FILMS[audio_key] if (vis_key != audio_key or vis_ss_ms != cur_a_ms) else None,
            "audio_source_start_ms": cur_a_ms if (vis_key != audio_key or vis_ss_ms != cur_a_ms) else None,
            "micro_zoom": zoom,
        })
        cur_a_ms += int(round(d * 1000))
        tot += d
    return tot


def add_pause(
    items: list[dict],
    chapter: str,
    vis_key: str,
    vis_ss_ms: int,
    dur_s: float,
    zoom: bool = False,
) -> float:
    assert vis_key not in VISUAL_FORBIDDEN
    d = q125(dur_s)
    items.append({
        "chapter": chapter,
        "source_path": FILMS[vis_key],
        "source_start_ms": vis_ss_ms,
        "duration_s": d,
        "film": "Pause",
        "audio_mode": "pause_ambient",
        "audio_gain_db": -12.0,
        "micro_zoom": zoom,
    })
    return d


def build_part_items(pid: str, manifest_v1: dict, manifest_exp: dict) -> tuple[list[dict], dict[int, Path], list[tuple[float, Path, float]]]:
    e1 = manifest_v1[pid]
    items: list[dict] = []
    narr_map: dict[int, Path] = {}
    sfx: list[tuple[float, Path, float]] = []

    if pid == "part_00_hook":
        ch = "ch00_hook"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -9.0))
        # Dylan Thomas 4K poem opening (36.10 -> 50.60 = 14.5s split cleanly across Saturn & Brand 4K)
        add_source_block(items, ch, "Interstellar (2014)", "inter_poem_4k", 36100, [
            ("inter_saturn", 145500, 5.5, False),
            ("inter_poem_4k", 41600, 9.0, False),
        ])
        add_pause(items, ch, "inter_poem_4k", 67500, 4.5)
        t_cur = 19.0
        sfx.append((max(0.0, t_cur - 0.15), SFX_DIR / "sub_boom.wav", -10.5))
        t_cur += add_narrator_block(items, narr_map, ch, e1[0], [
            ("bat_manor", 95000, 4.0, False),
            ("inter_saturn", 174000, 4.0, False),
            ("inc_fold", 64000, 4.0, False),
            ("pres_finale_4k", 180000, 3.875, False),
        ])
        t_cur += add_narrator_block(items, narr_map, ch, e1[1], [
            ("tdkr_florence", 262000, 4.5, False),
            ("inc_end", 242000, 5.5, False),
            ("plate_caine", 0, 5.5, True),
            ("bat_manor", 110500, 5.75, False),
        ])
        sfx.append((max(0.0, t_cur - 2.2), SFX_DIR / "cinematic_riser.wav", -11.0))

    elif pid == "part_01_batman":
        ch = "ch01_batman"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -10.0))
        add_narrator_block(items, narr_map, ch, e1[0], [
            ("bat_manor", 95000, 5.0, False),
            ("bat_manor", 100500, 4.5, False),
            ("plate_nolan", 0, 6.0, True),
            ("plate_young", 0, 5.5, True),
            ("bat_fall_fhd", 0, 4.0, False),
            ("bat_manor", 110500, 4.0, False),
            ("plate_nolan", 0, 7.375, True),
        ])
        # L-Cut interview (aud_bat_intv 39.3->66.3 = 27.0s) over 1080p plates & manor!
        add_source_block(items, ch, "Interview — Batman Begins", "aud_bat_intv", 39300, [
            ("plate_nolan", 0, 7.5, True),
            ("plate_young", 0, 7.0, True),
            ("bat_manor", 95000, 6.5, False),
            ("plate_caine", 0, 6.0, True),
        ], gain_db=0.5)
        add_narrator_block(items, narr_map, ch, e1[1], [
            ("plate_young", 0, 5.5, True),
            ("tdkr_monologue", 120000, 5.0, False),
            ("plate_caine", 0, 5.5, True),
            ("bat_manor", 100500, 4.0, False),
            ("bat_manor", 110500, 4.5, False),
            ("bat_fall_fhd", 0, 4.0, False),
            ("plate_young", 0, 5.0, True),
            ("tdkr_florence", 227000, 5.0, False),
            ("bat_manor", 95000, 5.5, False),
            ("bat_manor", 101000, 5.75, False),
        ])
        # Why do we fall? (20100 -> 27600 = 7.5s in bat_fall_fhd)
        add_source_block(items, ch, "Batman Begins (2005)", "bat_fall_fhd", 20100, [
            ("bat_fall_fhd", 20100, 7.5, False),
        ])
        add_pause(items, ch, "bat_fall_fhd", 27600, 2.5)
        # You still haven't given up on me -> Never (30500 -> 35500 = 5.0s)
        add_source_block(items, ch, "Batman Begins (2005)", "bat_fall_fhd", 30500, [
            ("bat_fall_fhd", 30500, 5.0, False),
        ])
        add_narrator_block(items, narr_map, ch, e1[2], [
            ("bat_manor", 95500, 5.0, False),
            ("tdk_tang", 14500, 3.0, False),
            ("plate_caine", 0, 6.0, True),
            ("bat_manor", 111000, 7.625, False),
        ])
        # Some men just want to watch the world burn (split at 10.5s + 5.75s over Joker/Manor for YPP)
        add_source_block(items, ch, "The Dark Knight (2008)", "tdk_tang", 64500, [
            ("tdk_tang", 64500, 10.5, False),
            ("bat_manor", 101000, 5.75, False),
        ])
        # NEW 20m EXPANSION: mem_exp_01 + Joker 4K & Gordon Ending 4K
        add_narrator_block(items, narr_map, ch, manifest_exp["mem_exp_01"], [
            ("tdkr_florence", 252000, 5.5, False),
            ("bat_joker", 95000, 5.5, False),
            ("bat_manor", 98000, 5.0, False),
            ("bat_gordon", 70000, 5.0, False),
            ("bat_gordon", 82000, 4.5, False),
        ])
        # Joker: civilized people eat each other (173.0 -> 184.5 = 11.5s)
        add_source_block(items, ch, "The Dark Knight (2008) — Interrogation", "bat_joker", 173000, [
            ("bat_joker", 173000, 11.5, False),
        ])
        # Gordon finale: sometimes people deserve more (45.0 -> 51.5 = 6.5s) + dark knight (126.5 -> 135.5 = 9.0s)
        add_source_block(items, ch, "The Dark Knight (2008) — Gordon Finale", "bat_gordon", 45000, [
            ("bat_gordon", 45000, 6.5, False),
        ])
        add_source_block(items, ch, "The Dark Knight (2008) — Silent Guardian", "bat_gordon", 126500, [
            ("bat_gordon", 126500, 9.0, False),
        ])
        add_narrator_block(items, narr_map, ch, e1[3], [
            ("tdkr_monologue", 130000, 5.5, False),
            ("bat_manor", 100500, 4.5, False),
            ("plate_caine", 0, 6.875, True),
        ])
        # Alfred leaves Bruce (keep <= 10.5s continuous per span!)
        add_source_block(items, ch, "The Dark Knight Rises (2012)", "tdkr_leaves", 95000, [
            ("tdkr_leaves", 95000, 9.0, False),
        ])
        add_source_block(items, ch, "The Dark Knight Rises (2012)", "tdkr_leaves", 201500, [
            ("tdkr_leaves", 201500, 8.5, False),
            ("tdkr_monologue", 198000, 6.5, False),
        ])
        add_pause(items, ch, "tdkr_monologue", 214000, 5.0)
        add_narrator_block(items, narr_map, ch, e1[4], [
            ("tdkr_monologue", 184000, 5.5, False),
            ("tdkr_florence", 227000, 5.5, False),
            ("tdkr_florence", 230000, 5.5, False),
            ("plate_caine", 0, 7.25, True),
        ])
        # Florence sunlit nod (17.0s split 10.0s + 7.0s cross-angle)
        add_source_block(items, ch, "The Dark Knight Rises (2012)", "tdkr_florence", 260000, [
            ("tdkr_florence", 260000, 10.0, False),
            ("tdkr_florence", 232000, 7.0, False),
        ], gain_db=1.0)
        tot_p1 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p1 - 2.2), SFX_DIR / "cinematic_riser.wav", -11.5))

    elif pid == "part_02_interstellar":
        ch = "ch02_interstellar"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -10.0))
        add_narrator_block(items, narr_map, ch, e1[0], [
            ("inter_saturn", 145000, 5.5, False),
            ("inter_plana", 90000, 5.5, False),
            ("inter_plana", 108000, 6.0, False),
            ("inter_plana", 154000, 6.0, False),
            ("inter_saturn", 173000, 6.5, False),
            ("plate_caine", 0, 5.0, True),
            ("inter_poem_4k", 5000, 4.875, False),
        ])
        # Brand Plan A (189.8 -> 212.8 = 23.0s split 11.5 + 11.5 with Endurance rocket B-roll)
        add_source_block(items, ch, "Interstellar (2014)", "inter_plana", 189800, [
            ("inter_plana", 189800, 11.5, False),
            ("inter_saturn", 146000, 11.5, False),
        ])
        # NEW 20m EXPANSION: mem_exp_02 + Cooper Murph 8K + Docking 4K + Tesseract
        add_narrator_block(items, narr_map, ch, manifest_exp["mem_exp_02"], [
            ("inter_cooper", 60000, 5.5, False),
            ("inter_docking", 48000, 5.5, False),
            ("inter_tesseract", 75000, 5.5, False),
            ("inter_cooper", 228000, 5.0, False),
            ("inter_plana", 110000, 5.125, False),
        ])
        # Cooper leaves Murph 8K: ghost (44.4->51.5 = 7.125) + docking no time caution (108.8->112.3 + 72.8->76.3 = 7.0) + tesseract (82.6->95.6 = 13.0)
        add_source_block(items, ch, "Interstellar (2014) — Ghost & Watch", "inter_cooper", 44400, [
            ("inter_cooper", 44400, 7.125, False),
        ])
        add_source_block(items, ch, "Interstellar (2014) — It's Necessary", "inter_docking", 72600, [
            ("inter_docking", 72600, 4.0, False),
        ])
        add_source_block(items, ch, "Interstellar (2014) — Tesseract", "inter_tesseract", 82600, [
            ("inter_tesseract", 82600, 13.0, False),
        ])
        add_narrator_block(items, narr_map, ch, e1[1], [
            ("inter_saturn", 150000, 5.5, False),
            ("inter_conf", 180000, 5.5, False),
            ("inter_saturn", 212000, 5.5, False),
            ("inter_conf", 205000, 5.5, False),
            ("inter_poem_4k", 67000, 6.0, False),
        ])
        # Dylan Thomas 4K L-Cut montage: 36.10 -> 67.60 = 31.5s across Saturn + Rocket + 4K Brand!
        add_source_block(items, ch, "Interstellar (2014) — Poem L-Cut", "inter_poem_4k", 36100, [
            ("inter_saturn", 146000, 9.5, False),
            ("inter_cooper", 272000, 10.5, False),
            ("inter_poem_4k", 56100, 11.5, False),
        ])
        add_pause(items, ch, "inter_poem_4k", 68000, 4.5)
        add_narrator_block(items, narr_map, ch, e1[2], [
            ("inter_saturn", 214000, 6.0, False),
            ("inter_conf", 143000, 5.5, False),
            ("inter_conf", 185000, 6.0, False),
            ("inter_conf", 208000, 6.0, False),
            ("plate_caine", 0, 5.5, True),
            ("inter_conf", 148000, 5.375, False),
        ])
        # Hospital confession: 45.5->61.5 = 16.0s split 10.0 + 6.0
        add_source_block(items, ch, "Interstellar (2014)", "inter_conf", 45500, [
            ("inter_conf", 45500, 10.0, False),
            ("inter_saturn", 214000, 6.0, False),
        ], gain_db=1.5)
        add_pause(items, ch, "inter_conf", 142000, 5.5)
        add_narrator_block(items, narr_map, ch, e1[3], [
            ("plate_topher", 0, 6.5, True),
            ("inter_saturn", 148000, 5.5, False),
            ("plate_caine", 0, 5.5, True),
            ("inter_poem_4k", 67500, 4.625, False),
        ])
        tot_p2 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p2 - 2.2), SFX_DIR / "cinematic_riser.wav", -11.5))

    elif pid == "part_03_inception":
        ch = "ch03_inception"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -10.5))
        add_narrator_block(items, narr_map, ch, e1[0], [
            ("inc_paris", 12000, 5.0, False),
            ("inc_fold", 64000, 6.0, False),
            ("inc_fold", 77000, 6.0, False),
            ("inc_paris", 16000, 5.0, False),
            ("plate_caine", 0, 5.5, True),
            ("inc_fold", 92000, 5.25, False),
        ])
        # Miles & Cobb Paris (13.5s < 15s)
        add_source_block(items, ch, "Inception (2010)", "inc_paris", 108500, [
            ("inc_paris", 108500, 13.5, False),
        ])
        # NEW 20m EXPANSION: mem_exp_03 with 4K zero-gravity corridor
        add_narrator_block(items, narr_map, ch, manifest_exp["mem_exp_03"], [
            ("inc_zerog", 35000, 6.0, False),
            ("inc_zerog", 72000, 6.0, False),
            ("inc_paris", 18000, 6.5, False),
            ("inc_end", 166000, 6.5, False),
        ])
        add_narrator_block(items, narr_map, ch, e1[1], [
            ("inc_fold", 65000, 5.5, False),
            ("plate_nolan", 0, 6.0, True),
            ("plate_caine", 0, 6.0, True),
            ("inc_end", 166000, 5.875, False),
        ])
        # 2018 Film4 Q&A (split 11.5 + 6.0 + 8.5)
        add_source_block(items, ch, "Film4 Q&A (2018) — L-Cut", "inc_qa", 70500, [
            ("inc_qa", 70500, 11.5, False),
            ("inc_zerog", 50000, 6.0, False),
            ("inc_end", 166000, 8.5, False),
        ], gain_db=0.5)
        add_pause(items, ch, "inc_end", 203000, 4.5)
        add_narrator_block(items, narr_map, ch, e1[2], [
            ("inc_end", 240000, 6.0, False),
            ("inc_end", 170000, 6.0, False),
            ("inc_end", 245000, 6.5, False),
            ("inc_fold", 66000, 6.0, False),
            ("plate_nolan", 0, 6.0, True),
            ("inc_end", 250000, 6.5, False),
        ])
        add_source_block(items, ch, "Inception (2010)", "inc_end", 138000, [
            ("inc_end", 138000, 5.5, False),
        ])
        add_source_block(items, ch, "Inception (2010)", "inc_end", 212000, [
            ("inc_end", 212000, 10.0, False),
            ("inc_end", 244000, 5.0, False),
        ])
        add_pause(items, ch, "inc_end", 248000, 4.5)
        tot_p3 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p3 - 1.5), SFX_DIR / "soft_chime_swell.wav", -11.0))

    elif pid == "part_04_prestige":
        ch = "ch04_prestige"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -10.5))
        add_narrator_block(items, narr_map, ch, e1[0], [
            ("pres_finale_4k", 12000, 6.0, False),
            ("pres_finale_4k", 180000, 5.0, False),
            ("pres_finale_4k", 204000, 6.0, False),
            ("pres_angier", 192000, 6.0, False),
            ("pres_finale_4k", 226000, 5.5, False),
            ("plate_caine", 0, 5.5, True),
            ("pres_angier", 244000, 5.5, False),
            ("pres_finale_4k", 214000, 5.75, False),
        ])
        # Cutter Three Acts AUDIO L-Cut onto 4K Prestige Finale workshop + magic shop!
        add_source_block(items, ch, "The Prestige (2006) — 4K", "aud_pres_3acts", 0, [
            ("pres_finale_4k", 169500, 14.0, False),
        ])
        add_source_block(items, ch, "The Prestige (2006) — 4K", "aud_pres_3acts", 102000, [
            ("pres_finale_4k", 183500, 10.0, False),
            ("pres_finale_4k", 204000, 12.0, False),
        ])
        # NEW 20m EXPANSION: mem_exp_04 + Borden/Angier 4K exchange
        add_narrator_block(items, narr_map, ch, manifest_exp["mem_exp_04"], [
            ("pres_finale_4k", 12000, 5.5, False),
            ("pres_finale_4k", 226000, 5.5, False),
            ("pres_angier", 245000, 6.0, False),
            ("pres_finale_4k", 156000, 6.0, False),
        ])
        # Cutter & Borden finale: 75.5 -> 89.5 (14.0s)
        add_source_block(items, ch, "The Prestige (2006) — Finale", "pres_finale_4k", 75500, [
            ("pres_finale_4k", 75500, 14.0, False),
        ])
        add_pause(items, ch, "pres_finale_4k", 215000, 4.0)
        add_narrator_block(items, narr_map, ch, e1[1], [
            ("plate_hugh", 0, 6.5, True),
            ("pres_finale_4k", 206000, 5.5, False),
            ("plate_caine", 0, 6.0, True),
            ("pres_angier", 195000, 5.5, False),
            ("pres_angier", 245000, 5.5, False),
            ("pres_finale_4k", 226000, 4.875, False),
        ])
        # Cutter & Angier (20.5s split 10.5 + 10.0 via 4K reaction cut)
        add_source_block(items, ch, "The Prestige (2006)", "pres_angier", 75500, [
            ("pres_angier", 75500, 10.5, False),
            ("pres_finale_4k", 132000, 10.0, False),
        ])
        add_pause(items, ch, "pres_angier", 244000, 4.0)
        tot_p4 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p4 - 2.2), SFX_DIR / "cinematic_riser.wav", -11.5))

    elif pid == "part_05_tenet":
        ch = "ch05_tenet"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -10.0))
        add_narrator_block(items, narr_map, ch, e1[0], [
            ("tenet_lunch", 0, 5.5, False),
            ("tenet_lunch", 5000, 5.0, False),
            ("tenet_lunch", 20000, 4.5, False),
            ("plate_caine", 0, 6.0, True),
            ("bat_manor", 95000, 5.5, False),
            ("inc_end", 242000, 6.0, False),
            ("tenet_lunch", 1000, 6.0, False),
        ])
        # Tenet London Club (20.0s split 11.0 + 9.0 with closeup reaction)
        add_source_block(items, ch, "Tenet (2020)", "tenet_lunch", 152500, [
            ("tenet_lunch", 152500, 11.0, False),
            ("tenet_lunch", 28000, 9.0, False),
        ])
        # NEW 20m EXPANSION: mem_exp_05 + Neil Temporal Farewell 4K
        add_narrator_block(items, narr_map, ch, manifest_exp["mem_exp_05"], [
            ("tenet_neil", 110000, 6.0, False),
            ("tenet_neil", 168000, 6.5, False),
            ("plate_nolan", 0, 6.5, True),
            ("plate_caine", 0, 6.25, True),
        ])
        # Neil goodbye 4K: 168.7 -> 193.5 = 24.8s split cleanly via Crosby London club reaction L-cut
        add_source_block(items, ch, "Tenet (2020) — Future in the Past", "tenet_neil", 168700, [
            ("tenet_neil", 168700, 12.5, False),
            ("tenet_lunch", 28000, 5.0, False),
            ("tenet_neil", 186200, 7.375, False),
        ])
        add_pause(items, ch, "plate_caine", 0, 5.5, zoom=True)
        add_narrator_block(items, narr_map, ch, e1[1], [
            ("plate_nolan", 0, 6.5, True),
            ("tdkr_florence", 262000, 5.5, False),
            ("inter_saturn", 148000, 5.5, False),
            ("plate_nolan", 0, 6.5, True),
            ("inc_fold", 66000, 5.5, False),
            ("pres_finale_4k", 206000, 5.5, False),
            ("plate_young", 0, 6.0, True),
            ("plate_caine", 0, 6.0, True),
            ("tdkr_monologue", 198000, 5.625, False),
        ])
        add_source_block(items, ch, "Archival Tribute — L-Cut", "aud_trib_arch", 205500, [
            ("plate_young", 0, 9.0, True),
        ], gain_db=0.5)
        add_source_block(items, ch, "Film4 Q&A (2018) — L-Cut", "inc_qa", 93800, [
            ("plate_caine", 0, 3.25, True),
        ], gain_db=0.5)
        add_pause(items, ch, "tdkr_florence", 262000, 2.5)
        add_pause(items, ch, "inter_poem_4k", 67500, 2.5)
        add_pause(items, ch, "inc_end", 245000, 2.5)
        add_narrator_block(items, narr_map, ch, e1[2], [
            ("tenet_lunch", 5000, 5.0, False),
            ("plate_caine", 0, 6.375, True),
        ])

    elif pid == "part_06_ending":
        ch = "ch06_ending"
        sfx.append((0.0, SFX_DIR / "sub_boom.wav", -10.5))
        add_narrator_block(items, narr_map, ch, e1[0], [
            ("plate_young", 0, 5.5, True),
            ("bat_manor", 110500, 4.5, False),
            ("inter_saturn", 148000, 5.5, False),
            ("inc_end", 242000, 5.0, False),
            ("tdkr_florence", 265000, 5.375, False),
        ])
        add_source_block(items, ch, "Mosaic — Batman Begins", "bat_fall_fhd", 24600, [
            ("bat_manor", 95500, 3.375, False),
        ])
        add_source_block(items, ch, "Mosaic — Batman Never", "bat_fall_fhd", 34700, [
            ("bat_manor", 111000, 1.5, False),
        ])
        add_source_block(items, ch, "Mosaic — Interstellar", "inter_poem_4k", 45500, [
            ("inter_saturn", 212000, 4.75, False),
        ])
        add_source_block(items, ch, "Mosaic — Inception", "inc_qa", 87900, [
            ("inc_end", 248000, 5.75, False),
        ])
        add_source_block(items, ch, "Mosaic — Tenet", "tenet_lunch", 170500, [
            ("tdkr_florence", 271000, 2.5, False),
        ])
        add_pause(items, ch, "plate_caine", 0, 8.5, zoom=True)
        add_narrator_block(items, narr_map, ch, e1[1], [
            ("plate_caine", 0, 4.625, True),
        ])

    return items, narr_map, sfx


def main() -> None:
    dry_run = "--build-only" in sys.argv
    manifest_v1 = json.loads((BASE / "narrator_all_manifest.json").read_text(encoding="utf-8"))
    manifest_exp = json.loads((BASE / "scripts_20m_fhd" / "narrator_20m_dual_manifest.json").read_text(encoding="utf-8"))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    parts_order = [
        "part_00_hook",
        "part_01_batman",
        "part_02_interstellar",
        "part_03_inception",
        "part_04_prestige",
        "part_05_tenet",
        "part_06_ending",
    ]
    total_dur = 0.0
    summary = []
    for idx, pid in enumerate(parts_order):
        items, narr_map, sfx_ev = build_part_items(pid, manifest_v1, manifest_exp)
        tl = build_scripted_memorial_timeline(items, fps="24", width=1920, height=1080)
        ypp = audit_ypp_compliance(tl, max_uncut_source_s=15.0, min_transformative_pct=45.0)
        p_out = OUT_ROOT / "parts" / pid
        tl.save(p_out)
        (p_out / "narr_map.json").write_text(json.dumps({str(k): str(v) for k, v in narr_map.items()}, indent=2), encoding="utf-8")
        (p_out / "sfx.json").write_text(json.dumps([(t, str(s), db) for t, s, db in sfx_ev], indent=2), encoding="utf-8")
        score_wav = SCORES_20M / f"score_part_{idx:02d}.wav"
        dur_s = float(Fraction(tl.total_frames) / tl.fps)
        total_dur += dur_s
        print(f"{pid:22s} | clips={len(tl.clips):2d} | dur={dur_s:6.2f}s | YPP={ypp['ypp_ok']} | max_uncut={ypp['max_uncut_source_s']:.2f}s | trans={ypp['transformative_pct']}% | viol={len(ypp['uncut_violations'])}")
        assert ypp["ypp_ok"], f"YPP failed for {pid}: {ypp}"
        summary.append({
            "part_id": pid,
            "score_wav": str(score_wav),
            "clips": len(tl.clips),
            "frames": tl.total_frames,
            "duration_s": dur_s,
            "ypp": ypp,
        })

    (OUT_ROOT / "summary.json").write_text(json.dumps({"total_duration_s": total_dur, "parts": summary}, indent=2), encoding="utf-8")
    print(f"\nTOTAL BAN 1 MEMORIAL 20M FHD = {total_dur:.2f}s ({total_dur/60.0:.2f} min)")


if __name__ == "__main__":
    main()
