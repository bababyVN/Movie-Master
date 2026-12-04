"""Build and validate Bản 2: Cinema Essay Tribute 20m Full HD ('The Architecture of Sacrifice')."""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import build_scripted_memorial_timeline
from movie_editor.tribute import audit_ypp_compliance, quantize_cuts_to_beats

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
EXP_DIR = BASE / "fhd_expanded"
FHD_POC_SRC = BASE / "tribute_poc" / "fhd_sources"
PLATES = BASE / "plates"
SFX_DIR = BASE / "sfx"
OUT_ROOT = BASE / "tribute_20m_fhd"

FILMS = {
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
    # Audio-only 720p/archival sources (NEVER used visually)
    "aud_tdkr_grave": str(PARTS_DIR / "part_01_batman" / "films" / "tdkr_alfred_grave_florence.mp4"),
    "aud_pres_3acts": str(PARTS_DIR / "part_04_prestige" / "films" / "prestige_three_acts_cutter.mp4"),
}
FORBIDDEN = {"aud_tdkr_grave", "aud_pres_3acts"}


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
        assert src_key not in FORBIDDEN, f"Forbidden visual key: {src_key}"
        out.append({"source_path": FILMS[src_key], "source_start_ms": ss_ms, "duration_s": u / 8.0, "micro_zoom": zoom})
    return out


def add_essay(items: list[dict], narr_map: dict[int, Path], ch: str, entry: dict, visual_shots: list[tuple[str, int, float, bool]]) -> float:
    dur_s = q125(float(entry["duration_s"]) + 0.04)
    shots = distribute_shots(dur_s, visual_shots)
    wav_p = Path(entry["wav_path"])
    for si, sh in enumerate(shots):
        narr_map[len(items) + 1] = wav_p
        items.append({
            "chapter": ch,
            "source_path": sh["source_path"],
            "source_start_ms": sh["source_start_ms"],
            "duration_s": sh["duration_s"],
            "film": "Essay Commentary",
            "audio_mode": "narrator",
            "audio_gain_db": 0.0,
            "narration": entry["text"] if si == 0 else "",
            "micro_zoom": sh["micro_zoom"],
        })
    return dur_s


def add_dialogue(
    items: list[dict],
    ch: str,
    label: str,
    audio_key: str,
    audio_ss_ms: int,
    visual_slices: list[tuple[str, int, float, bool]],
    gain_db: float = 0.0,
) -> float:
    cur_a = audio_ss_ms
    tot = 0.0
    for vk, vss, dur_s, zoom in visual_slices:
        assert vk not in FORBIDDEN, f"Forbidden visual key: {vk}"
        d = q125(dur_s)
        items.append({
            "chapter": ch,
            "source_path": FILMS[vk],
            "source_start_ms": vss,
            "duration_s": d,
            "film": label,
            "audio_mode": "source",
            "audio_gain_db": gain_db,
            "audio_source_path": FILMS[audio_key] if (vk != audio_key or vss != cur_a) else None,
            "audio_source_start_ms": cur_a if (vk != audio_key or vss != cur_a) else None,
            "micro_zoom": zoom,
        })
        cur_a += int(round(d * 1000))
        tot += d
    return tot


def add_montage(items: list[dict], ch: str, label: str, slices: list[tuple[str, int, float, bool]], mode: str = "montage") -> float:
    tot = 0.0
    for vk, vss, dur_s, zoom in slices:
        assert vk not in FORBIDDEN
        d = max(0.5, round(dur_s * 24.0) / 24.0)
        items.append({
            "chapter": ch,
            "source_path": FILMS[vk],
            "source_start_ms": vss,
            "duration_s": d,
            "film": label,
            "audio_mode": mode,
            "audio_gain_db": -16.0,
            "micro_zoom": zoom,
        })
        tot += d
    return tot


def build_act(act_id: str, manifest: dict, act4_beats: list[int]) -> tuple[list[dict], dict[int, Path], list[tuple[float, str, float]]]:
    items: list[dict] = []
    narr_map: dict[int, Path] = {}
    sfx: list[tuple[float, str, float]] = []
    t = 0.0

    if act_id == "act_01_shadow":
        ch = "act01_shadow"
        sfx.append((0.0, "sub_boom.wav", -9.0))
        t += add_essay(items, narr_map, ch, manifest["ess_01"], [
            ("bat_manor", 95000, 5.0, False),
            ("inter_saturn", 145500, 5.0, False),
            ("inc_fold", 64000, 4.5, False),
            ("tdkr_monologue", 120000, 4.5, False),
            ("plate_caine", 0, 4.5, True),
        ])
        sfx.append((max(0.0, t - 0.1), "sub_boom.wav", -10.5))
        # TDK Alfred Tangerine monologue (64.5->80.75 = 16.25s) L-Cut over Wayne Manor burning + Joker
        t += add_dialogue(items, ch, "The Dark Knight — World Burn", "tdk_tang", 64500, [
            ("tdk_tang", 64500, 8.5, False),
            ("bat_joker", 95000, 4.5, False),
            ("bat_manor", 100500, 3.25, False),
        ])
        # Joker responds (173.04->184.54 = 11.5s)
        t += add_dialogue(items, ch, "The Dark Knight — Joker", "bat_joker", 173000, [
            ("bat_joker", 173000, 11.5, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_01b"], [
            ("bat_joker", 128000, 5.0, False),
            ("bat_manor", 95000, 5.5, False),
            ("bat_gordon", 80000, 5.5, False),
            ("plate_caine", 0, 5.0, True),
        ])
        # Batman Begins: burnt ruins -> Why do we fall? (0.0->15.5 split 8.0 + 7.5 via manor) + 20.1->27.6 = 7.5
        t += add_dialogue(items, ch, "Batman Begins — I Failed", "bat_fall_fhd", 3500, [
            ("bat_fall_fhd", 3500, 7.5, False),
            ("bat_manor", 110500, 5.0, False),
        ])
        t += add_dialogue(items, ch, "Batman Begins — Why We Fall", "bat_fall_fhd", 20100, [
            ("bat_fall_fhd", 20100, 7.5, False),
        ])
        # Gordon ending: truth isn't good enough (45.2->51.7) + faith rewarded (79.5->81.5 + 101.7->106.7)
        t += add_dialogue(items, ch, "TDK — Faith Rewarded", "bat_gordon", 45200, [
            ("bat_gordon", 45200, 6.5, False),
        ])
        t += add_dialogue(items, ch, "Tenet — Faith in Mechanics", "tenet_neil", 145000, [
            ("tenet_neil", 145000, 7.75, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_02"], [
            ("bat_joker", 130000, 4.5, False),
            ("bat_fall_fhd", 20000, 5.0, False),
            ("tenet_neil", 168000, 5.0, False),
            ("inter_cooper", 0, 5.0, False),
            ("plate_nolan", 0, 4.5, True),
        ])
        # The Machine rhythmic atmospheric montage (~68s building tension into Act II -> total ~240s)
        sfx.append((max(0.0, t - 2.0), "cinematic_riser.wav", -11.5))
        t += add_montage(items, ch, "Act I Montage — Shadows", [
            ("bat_manor", 96000, 5.0, False),
            ("bat_joker", 40000, 5.0, False),
            ("bat_gordon", 17000, 5.0, False),
            ("tdkr_monologue", 45000, 5.0, False),
            ("inc_zerog", 35000, 5.0, False),
            ("tenet_neil", 56000, 5.0, False),
            ("bat_manor", 104000, 5.5, False),
            ("inter_cooper", 228000, 6.0, False),
            ("pres_finale_4k", 228000, 6.0, False),
            ("bat_gordon", 120000, 6.0, False),
            ("tdkr_monologue", 214000, 5.5, False),
            ("bat_joker", 215000, 5.0, False),
            ("bat_gordon", 97000, 5.0, False),
            ("tenet_neil", 95000, 5.0, False),
            ("bat_manor", 110000, 5.5, False),
            ("inter_docking", 60000, 5.5, False),
            ("inc_fold", 80000, 6.0, False),
        ], mode="montage")
        t += add_montage(items, ch, "Act I Breath", [("bat_manor", 112000, 5.0, False)], mode="pause_ambient")

    elif act_id == "act_02_time":
        ch = "act02_time"
        sfx.append((0.0, "sub_boom.wav", -10.0))
        t += add_essay(items, narr_map, ch, manifest["ess_03"], [
            ("inter_cooper", 0, 5.0, False),
            ("tdkr_monologue", 95000, 5.0, False),
            ("inter_cooper", 48000, 5.0, False),
            ("inter_saturn", 145500, 5.0, False),
        ])
        # Cooper: ghost of your children's future (44.4->51.9 = 7.5)
        t += add_dialogue(items, ch, "Interstellar — Ghost of Future", "inter_cooper", 44400, [
            ("inter_cooper", 44400, 7.5, False),
        ])
        # Stay, Dad! (96.5->111.5 = 15.0 split 9.0 + 6.0 clean!)
        t += add_dialogue(items, ch, "Interstellar — It Says Stay", "inter_cooper", 96500, [
            ("inter_cooper", 96500, 9.0, False),
            ("inter_cooper", 60000, 6.0, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_03b"], [
            ("inter_cooper", 228000, 5.5, False),
            ("inter_saturn", 174000, 5.5, False),
            ("inter_cooper", 132000, 6.0, False),
        ])
        # Watch & Relativity: 138.8->156.3 = 17.5s split 10.0 + 7.5 across closeups
        t += add_dialogue(items, ch, "Interstellar — Time Runs Slowly", "inter_cooper", 138800, [
            ("inter_cooper", 138800, 10.0, False),
            ("inter_cooper", 272000, 7.5, False),
        ])
        # Brand Plan A: 189.8->208.3 = 18.5s split 9.5 + 9.0 Saturn
        t += add_dialogue(items, ch, "Interstellar — Plan A", "inter_plana", 189800, [
            ("inter_plana", 189800, 9.5, False),
            ("inter_saturn", 146000, 9.0, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_04"], [
            ("inter_plana", 110000, 5.5, False),
            ("tdkr_monologue", 120000, 5.5, False),
            ("tdkr_leaves", 130000, 5.5, False),
            ("inter_cooper", 180000, 5.0, False),
        ])
        # Alfred leaves Bruce monologue: 95.0->117.5 = 22.5s split 11.5 + 11.0 via Wayne Manor rain/Bruce
        t += add_dialogue(items, ch, "TDKR — Never Bury You", "tdkr_monologue", 95000, [
            ("tdkr_monologue", 95000, 11.5, False),
            ("tdkr_leaves", 106500, 11.0, False),
        ])
        # Tesseract Murph: 82.68->102.18 = 19.5s split 10.0 + 9.5 via Cooper bedside flash
        t += add_dialogue(items, ch, "Interstellar — Tesseract", "inter_tesseract", 82680, [
            ("inter_tesseract", 82680, 10.0, False),
            ("inter_cooper", 108000, 9.5, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_05"], [
            ("inter_tesseract", 66000, 5.0, False),
            ("inter_conf", 143000, 5.0, False),
            ("inter_conf", 185000, 5.0, False),
            ("plate_caine", 0, 5.5, True),
        ])
        # Hospital confession: 49.0->60.0 = 11.0s
        t += add_dialogue(items, ch, "Interstellar — Forgive Me", "inter_conf", 49000, [
            ("inter_conf", 49000, 11.0, False),
        ], gain_db=1.5)
        t += add_essay(items, narr_map, ch, manifest["ess_05b"], [
            ("inter_cooper", 192000, 5.5, False),
            ("tdkr_monologue", 201000, 5.5, False),
            ("inter_saturn", 214000, 5.0, False),
        ])
        # Valor is Dead swell montage to reach ~260s clean
        t += add_montage(items, ch, "Act II Montage — Departure", [
            ("inter_cooper", 24000, 5.0, False),
            ("tdkr_monologue", 178000, 5.0, False),
            ("inter_saturn", 154000, 5.0, False),
            ("inter_docking", 48000, 5.0, False),
            ("inter_tesseract", 110000, 5.0, False),
            ("tdkr_leaves", 206000, 5.0, False),
            ("inter_cooper", 160000, 5.5, False),
            ("inter_plana", 155000, 5.5, False),
            ("inter_saturn", 190000, 6.0, False),
        ], mode="montage")
        t += add_montage(items, ch, "Act II Breath", [("inter_saturn", 220000, 4.5, False)], mode="pause_ambient")

    elif act_id == "act_03_illusion":
        ch = "act03_illusion"
        sfx.append((0.0, "sub_boom.wav", -10.0))
        t += add_essay(items, narr_map, ch, manifest["ess_06"], [
            ("pres_finale_4k", 12000, 5.5, False),
            ("inc_fold", 64000, 5.5, False),
            ("inc_zerog", 72000, 5.0, False),
            ("pres_finale_4k", 228000, 5.5, False),
        ])
        # Cutter 3 acts in 4K (aud_pres_3acts 0->14.0 + 24.5->38.5 + Borden 108.7->130.7)
        t += add_dialogue(items, ch, "The Prestige — Three Acts", "aud_pres_3acts", 0, [
            ("pres_finale_4k", 169500, 10.0, False),
            ("pres_finale_4k", 12000, 4.0, False),
        ])
        t += add_dialogue(items, ch, "The Prestige — The Hardest Part", "aud_pres_3acts", 24500, [
            ("pres_finale_4k", 193000, 12.0, False),
            ("pres_finale_4k", 205000, 2.5, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_07"], [
            ("pres_finale_4k", 156000, 5.5, False),
            ("plate_hugh", 0, 5.5, True),
            ("inc_paris", 12000, 5.0, False),
            ("plate_caine", 0, 5.5, True),
        ])
        # Borden vs Angier finale 4K (75.9->104.9 split into <= 10.5s shot pairs + 108.7->130.7)
        t += add_dialogue(items, ch, "The Prestige — All For Nothing", "pres_finale_4k", 75900, [
            ("pres_finale_4k", 75900, 10.5, False),
            ("pres_finale_4k", 12000, 8.5, False),
            ("pres_finale_4k", 94900, 10.0, False),
        ])
        t += add_dialogue(items, ch, "The Prestige — Make Them Wonder", "pres_finale_4k", 108700, [
            ("pres_finale_4k", 108700, 11.0, False),
            ("pres_finale_4k", 228000, 11.0, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_07b"], [
            ("pres_angier", 192000, 5.5, False),
            ("inc_fold", 77000, 5.5, False),
            ("inc_end", 242000, 5.5, False),
            ("pres_finale_4k", 206000, 4.5, False),
        ])
        # Film4 2018 Q&A L-Cut over 4K zero-gravity corridor + Paris folding!
        t += add_dialogue(items, ch, "Film4 Q&A — Reality vs Dream", "inc_qa", 71300, [
            ("inc_qa", 71300, 9.0, False),
            ("inc_zerog", 30000, 6.5, False),
            ("inc_fold", 66000, 7.0, False),
        ], gain_db=0.5)
        # Miles begs Cobb: Come back to reality (108.7->129.45 split 10.5 + 10.25)
        t += add_dialogue(items, ch, "Inception — Back to Reality", "inc_paris", 108700, [
            ("inc_paris", 108700, 10.5, False),
            ("inc_end", 168000, 10.25, False),
        ])
        # Time climax build montage (~36s)
        t += add_montage(items, ch, "Act III Montage — Labyrinth", [
            ("inc_zerog", 60000, 5.5, False),
            ("inc_fold", 86000, 5.5, False),
            ("pres_finale_4k", 36000, 5.5, False),
            ("inc_paris", 16000, 5.5, False),
            ("inc_zerog", 92000, 5.5, False),
            ("inc_end", 245000, 5.5, False),
            ("pres_angier", 245000, 5.5, False),
            ("inc_fold", 68000, 5.5, False),
            ("pres_finale_4k", 214000, 5.5, False),
            ("inc_end", 249000, 5.5, False),
        ], mode="montage")
        t += add_montage(items, ch, "Act III Breath", [("inc_end", 203000, 4.5, False)], mode="pause_ambient")

    elif act_id == "act_04_defiance":
        ch = "act04_defiance"
        sfx.append((0.0, "sub_boom.wav", -10.5))
        t += add_essay(items, narr_map, ch, manifest["ess_08"], [
            ("bat_fall_fhd", 0, 5.0, False),
            ("inter_docking", 36000, 5.0, False),
            ("tenet_neil", 110000, 4.0, False),
            ("plate_caine", 0, 4.0, True),
        ])
        # Clean audio drop silence (0.625s) -> You still haven't given up on me -> NEVER!
        t += add_montage(items, ch, "Pre-Drop Breath", [("bat_manor", 95000, 0.625, False)], mode="pause_ambient")
        sfx.append((t, "sub_boom.wav", -7.5))
        t += add_dialogue(items, ch, "Batman Begins — NEVER", "bat_fall_fhd", 30680, [
            ("bat_fall_fhd", 30680, 4.875, False),
        ])
        # Interstellar Docking: It's not possible / No it's necessary (72.8->76.8) + no time for caution (108.8->112.8)
        t += add_dialogue(items, ch, "Interstellar — Necessary", "inter_docking", 72800, [
            ("inter_docking", 72800, 4.0, False),
        ])
        t += add_dialogue(items, ch, "Interstellar — No Time for Caution", "inter_docking", 108800, [
            ("inter_docking", 108800, 4.0, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_09"], [
            ("inter_docking", 48000, 5.5, False),
            ("bat_gordon", 70000, 5.5, False),
            ("inter_poem_4k", 38000, 5.0, False),
            ("tenet_neil", 120000, 5.0, False),
        ])
        # BEAT-SYNC MONTAGE under Dylan Thomas 4K poem (36.1 -> 67.35 = 31.25s) quantized to Shattered Empire beats!
        raw_cuts_ms = list(range(0, 31250, 2200))
        local_beats = [b - 60000 for b in act4_beats if 60000 <= b <= 96000]
        snapped = quantize_cuts_to_beats(raw_cuts_ms, local_beats or raw_cuts_ms, tolerance_ms=350, min_gap_ms=1400, fps=Fraction(24, 1))
        if snapped[0] != 0:
            snapped[0] = 0
        # Build exact beat slices summing to 31.25s = 750 frames
        beat_durs = [(snapped[i + 1] - snapped[i]) / 1000.0 for i in range(len(snapped) - 1)]
        rem = 31.25 - sum(beat_durs)
        if rem >= 1.25:
            beat_durs.append(rem)
        elif beat_durs:
            beat_durs[-1] += rem
        rapid_pool = [
            ("inter_poem_4k", 36100),
            ("inter_docking", 52000),
            ("inc_zerog", 36000),
            ("bat_manor", 100500),
            ("inter_cooper", 285000),
            ("pres_finale_4k", 12000),
            ("inter_docking", 84000),
            ("tenet_neil", 22000),
            ("bat_gordon", 82000),
            ("inter_docking", 132000),
            ("inc_zerog", 82000),
            ("inter_poem_4k", 60000),
            ("inter_docking", 188000),
            ("bat_manor", 110500),
        ]
        rapid_slices = [
            (rapid_pool[k % len(rapid_pool)][0], rapid_pool[k % len(rapid_pool)][1], d, False)
            for k, d in enumerate(beat_durs)
        ]
        sfx.append((max(0.0, t - 2.2), "cinematic_riser.wav", -10.0))
        t += add_dialogue(items, ch, "Beat-Sync Climax — Rage Against Dying Light", "inter_poem_4k", 36100, rapid_slices)
        t += add_essay(items, narr_map, ch, manifest["ess_09b"], [
            ("tenet_neil", 137000, 5.5, False),
            ("bat_gordon", 88000, 5.5, False),
            ("inter_docking", 156000, 5.0, False),
            ("plate_nolan", 0, 5.0, True),
        ])
        # Tenet Neil: Just saved the world + bomb that didn't go off
        t += add_dialogue(items, ch, "Tenet — Bomb That Didn't Go Off", "tenet_neil", 137300, [
            ("tenet_neil", 137300, 8.75, False),
        ])
        t += add_dialogue(items, ch, "Tenet — Only One That Did", "tenet_neil", 234300, [
            ("tenet_neil", 234300, 4.5, False),
        ])
        # Gordon ending: 101.7->135.7 = 34.0s broken cleanly into <=11.5s cuts across Gordon + Batman chase!
        t += add_dialogue(items, ch, "TDK — A Dark Knight", "bat_gordon", 101700, [
            ("bat_gordon", 101700, 11.5, False),
            ("bat_gordon", 84000, 11.0, False),
            ("bat_gordon", 124200, 11.5, False),
        ])
        sfx.append((max(0.0, t - 1.5), "sub_boom.wav", -9.0))
        # Shattered Empire drum finale ride (~86s escalating beat montage!)
        t += add_montage(items, ch, "Act IV Montage — Shattered Empire", [
            ("inter_docking", 179000, 4.0, False),
            ("tenet_neil", 41000, 4.0, False),
            ("bat_joker", 220000, 4.0, False),
            ("inc_zerog", 112000, 4.5, False),
            ("inter_cooper", 295000, 4.5, False),
            ("pres_finale_4k", 180000, 4.5, False),
            ("bat_gordon", 118000, 5.0, False),
            ("inter_docking", 192000, 5.0, False),
            ("tenet_neil", 125000, 5.0, False),
            ("bat_manor", 111000, 4.5, False),
            ("inter_docking", 84000, 4.0, False),
            ("inc_zerog", 42000, 4.0, False),
            ("bat_gordon", 82000, 4.0, False),
            ("inter_cooper", 275000, 4.0, False),
            ("tenet_neil", 65000, 4.0, False),
            ("pres_finale_4k", 12000, 4.0, False),
            ("bat_joker", 150000, 4.5, False),
            ("inter_docking", 156000, 4.5, False),
            ("bat_manor", 104000, 4.5, False),
        ], mode="montage")
        t += add_montage(items, ch, "Act IV Silence Drop", [("plate_caine", 0, 3.5, True)], mode="pause_ambient")

    elif act_id == "act_05_daylight":
        ch = "act05_daylight"
        sfx.append((0.0, "soft_chime_swell.wav", -11.0))
        t += add_essay(items, narr_map, ch, manifest["ess_10"], [
            ("tdkr_florence", 252000, 5.0, False),
            ("tenet_neil", 168000, 5.0, False),
            ("inc_end", 242000, 4.5, False),
            ("plate_caine", 0, 4.5, True),
        ])
        # Tenet Neil: end of a beautiful friendship (168.7->193.7 = 25.0s split cleanly via Crosby London reflection L-Cut)
        t += add_dialogue(items, ch, "Tenet — Beautiful Friendship", "tenet_neil", 168700, [
            ("tenet_neil", 168700, 12.5, False),
            ("tenet_lunch", 28000, 4.5, False),
            ("tenet_neil", 185700, 8.0, False),
        ])
        # TDKR Alfred Grave->Florence monologue (aud_tdkr_grave 70.25->114.25 = 44.0s) clean L-Cut over 1080p Florence & Manor!
        t += add_dialogue(items, ch, "TDKR — Florence Cafe Vision", "aud_tdkr_grave", 70250, [
            ("tdkr_monologue", 198000, 11.0, False),
            ("tdkr_florence", 227000, 11.0, False),
            ("tdkr_florence", 252000, 11.0, False),
            ("tdkr_florence", 265000, 11.0, False),
        ], gain_db=1.0)
        t += add_essay(items, narr_map, ch, manifest["ess_11"], [
            ("tenet_neil", 195000, 5.5, False),
            ("tdkr_florence", 260000, 5.5, False),
            ("inc_end", 166000, 5.0, False),
            ("inc_end", 214000, 4.5, False),
        ])
        # Inception homecoming (138.76->142.0 + 212.0->220.0 = 11.25s)
        t += add_dialogue(items, ch, "Inception — Welcome Home", "inc_end", 138760, [
            ("inc_end", 138760, 3.25, False),
        ])
        t += add_dialogue(items, ch, "Inception — Look Who's Here", "inc_end", 212000, [
            ("inc_end", 212000, 8.0, False),
        ])
        t += add_essay(items, narr_map, ch, manifest["ess_11b"], [
            ("tdkr_florence", 262000, 5.0, False),
            ("inc_end", 244000, 5.0, False),
            ("plate_caine", 0, 5.5, True),
        ])
        # Film4 Q&A: And it's been a dream for me. Thank you. (94.0->96.5) + Tenet: Goodbye, Sir Michael (170.5->173.0)
        t += add_dialogue(items, ch, "Film4 Q&A — A Dream For Me", "inc_qa", 93800, [
            ("plate_caine", 0, 3.0, True),
        ], gain_db=0.5)
        t += add_dialogue(items, ch, "Tenet — Goodbye Sir Michael", "tenet_lunch", 170500, [
            ("tenet_lunch", 170500, 3.0, False),
        ])
        t += add_montage(items, ch, "Act V Quiet Warmth", [
            ("tdkr_florence", 268000, 4.5, False),
            ("plate_young", 0, 5.0, True),
        ], mode="pause_ambient")
        t += add_essay(items, narr_map, ch, manifest["ess_12"], [
            ("plate_young", 0, 5.5, True),
            ("bat_manor", 110500, 4.5, False),
            ("inter_saturn", 148000, 4.5, False),
            ("inc_end", 248000, 4.5, False),
            ("plate_caine", 0, 4.5, True),
        ])
        t += add_montage(items, ch, "Act V Finale Hold", [
            ("tdkr_florence", 262000, 6.0, False),
            ("inc_end", 244000, 6.0, False),
            ("inter_cooper", 228000, 6.0, False),
            ("tenet_neil", 200000, 6.0, False),
            ("plate_caine", 0, 12.0, True),
        ], mode="pause_ambient")

    return items, narr_map, sfx


def main() -> None:
    manifest = json.loads((BASE / "scripts_20m_fhd" / "narrator_20m_dual_manifest.json").read_text(encoding="utf-8"))
    act4_beats = json.loads((OUT_ROOT / "beats" / "act4_shattered.json").read_text(encoding="utf-8"))["beat_times_ms"]

    acts = ["act_01_shadow", "act_02_time", "act_03_illusion", "act_04_defiance", "act_05_daylight"]
    all_items: list[dict] = []
    all_narr_map: dict[int, Path] = {}
    all_sfx: list[tuple[float, str, float]] = []
    act_meta = []
    cum_s = 0.0

    for aid in acts:
        items, nmap, sfx_ev = build_act(aid, manifest, act4_beats)
        tl_act = build_scripted_memorial_timeline(items, fps="24", width=1920, height=1080)
        ypp = audit_ypp_compliance(tl_act, max_uncut_source_s=15.0, min_transformative_pct=45.0)
        dur_s = float(Fraction(tl_act.total_frames) / tl_act.fps)
        act_dir = OUT_ROOT / "acts" / aid
        tl_act.save(act_dir)
        (act_dir / "narr_map.json").write_text(json.dumps({str(k): str(v) for k, v in nmap.items()}, indent=2), encoding="utf-8")
        (act_dir / "sfx.json").write_text(json.dumps([(round(ts, 3), name, db) for ts, name, db in sfx_ev], indent=2), encoding="utf-8")

        base_idx = len(all_items)
        all_items.extend(items)
        for k, v in nmap.items():
            all_narr_map[base_idx + k] = v
        for ts, name, db in sfx_ev:
            all_sfx.append((cum_s + ts, name, db))
        cum_s += dur_s
        narr_dur = sum(float(c.frames) / 24.0 for c in tl_act.clips if c.audio_mode == "narrator")
        print(f"{aid:16s} | clips={len(tl_act.clips):2d} | dur={dur_s:6.2f}s | narr={narr_dur:5.1f}s ({narr_dur*100/dur_s:4.1f}%) | YPP={ypp['ypp_ok']} | max_uncut={ypp['max_uncut_source_s']:.2f}s | trans={ypp['transformative_pct']}%")
        assert ypp["ypp_ok"], f"YPP failed for {aid}: {ypp}"
        act_meta.append({"act_id": aid, "clips": len(tl_act.clips), "frames": tl_act.total_frames, "duration_s": dur_s, "ypp": ypp})

    tl_full = build_scripted_memorial_timeline(all_items, fps="24", width=1920, height=1080)
    full_ypp = audit_ypp_compliance(tl_full, max_uncut_source_s=15.0, min_transformative_pct=45.0)
    narr_tot = sum(float(c.frames) / 24.0 for c in tl_full.clips if c.audio_mode == "narrator")
    print(f"\nTOTAL BAN 2 TRIBUTE 20M FHD = {cum_s:.2f}s ({cum_s/60.0:.2f} min) | essay_commentary={narr_tot:.1f}s ({narr_tot*100/cum_s:.1f}%) | YPP={full_ypp['ypp_ok']} | max_uncut={full_ypp['max_uncut_source_s']:.2f}s | trans={full_ypp['transformative_pct']}%")
    assert full_ypp["ypp_ok"], f"Full YPP audit failed: {full_ypp}"

    tl_full.save(OUT_ROOT)
    (OUT_ROOT / "narr_map.json").write_text(json.dumps({str(k): str(v) for k, v in all_narr_map.items()}, indent=2), encoding="utf-8")
    (OUT_ROOT / "sfx.json").write_text(json.dumps([(round(ts, 3), name, db) for ts, name, db in all_sfx], indent=2), encoding="utf-8")
    (OUT_ROOT / "summary.json").write_text(json.dumps({"total_duration_s": cum_s, "essay_commentary_s": narr_tot, "ypp": full_ypp, "acts": act_meta}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
