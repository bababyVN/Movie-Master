import json
import math
import sys
import wave
from pathlib import Path
import numpy as np

sys.path.insert(0, r"F:\ai_movie_editor")
from movie_editor.memorial import (
    assemble_memorial_audio,
    build_scripted_memorial_timeline,
)
from movie_editor.render import (
    RenderSettings,
    burn_subtitles,
    mux_voice,
    render_timeline,
)
from movie_editor.timeline import Timeline

BASE = Path(r"F:\AME_caine_003")
PARTS_DIR = BASE / "parts"
PLATES = BASE / "plates"
NORM_MUSIC = BASE / "music" / "norm"
SFX_DIR = BASE / "sfx"
TRANSCRIPTS_DIR = BASE / "transcripts"

FILMS = {
    "inter_poem": str(PARTS_DIR / "part_00_hook" / "films" / "interstellar_dylan_thomas.mp4"),
    "inter_plana": str(PARTS_DIR / "part_02_interstellar" / "films" / "interstellar_brand_plan_a.mp4"),
    "inter_conf": str(PARTS_DIR / "part_02_interstellar" / "films" / "interstellar_brand_confession.mp4"),
    "inter_saturn": str(PARTS_DIR / "part_02_interstellar" / "films" / "interstellar_endurance_saturn_broll.mp4"),
    "bat_fall": str(PARTS_DIR / "part_01_batman" / "films" / "batman_why_we_fall.mp4"),
    "bat_manor": str(PARTS_DIR / "part_01_batman" / "films" / "batman_begins_manor_burns_broll.mp4"),
    "bat_intv": str(PARTS_DIR / "part_01_batman" / "films" / "caine_nolan_batman_interview.mp4"),
    "tdk_tang": str(PARTS_DIR / "part_01_batman" / "films" / "tdk_tangerine_alfred.mp4"),
    "tdkr_leaves": str(PARTS_DIR / "part_01_batman" / "films" / "tdkr_alfred_leaves_bruce.mp4"),
    "tdkr_grave": str(PARTS_DIR / "part_01_batman" / "films" / "tdkr_wayne_grave_crying.mp4"),
    "tdkr_florence": str(PARTS_DIR / "part_01_batman" / "films" / "tdkr_florence_cafe_ending.mp4"),
    "inc_paris": str(PARTS_DIR / "part_03_inception" / "films" / "inception_miles_cobb_paris.mp4"),
    "inc_fold": str(PARTS_DIR / "part_03_inception" / "films" / "inception_paris_folding_broll.mp4"),
    "inc_qa": str(PARTS_DIR / "part_03_inception" / "films" / "caine_inception_qa_2018.mp4"),
    "inc_end": str(PARTS_DIR / "part_03_inception" / "films" / "inception_ending_airport_home.mp4"),
    "pres_3acts": str(PARTS_DIR / "part_04_prestige" / "films" / "prestige_three_acts_cutter.mp4"),
    "pres_angier": str(PARTS_DIR / "part_04_prestige" / "films" / "prestige_cutter_angier_talk.mp4"),
    "tenet_lunch": str(PARTS_DIR / "part_05_tenet" / "films" / "tenet_crosby_lunch_goodbye.mp4"),
    "trib_arch": str(PARTS_DIR / "part_05_tenet" / "films" / "caine_nolan_tribute_archive.mp4"),
    "plate_caine": str(PLATES / "caine_stage_16x9.jpg"),
    "plate_young": str(PLATES / "caine_young_16x9.jpg"),
    "plate_nolan": str(PLATES / "christopher_nolan_16x9.jpg"),
    "plate_topher": str(PLATES / "topher_grace_16x9.jpg"),
    "plate_hugh": str(PLATES / "hugh_jackman_16x9.jpg"),
}


def q125(sec: float) -> float:
    """Round UP to nearest 0.125s (3 frames @ 24fps = 3000 audio samples exact)."""
    return math.ceil(sec * 8.0) / 8.0


def distribute_shots(total_s: float, shots: list[tuple[str, int, float, bool]]) -> list[dict]:
    """Scale shot weights strictly to exact 0.125s multiples summing to total_s."""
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
    """Add multi-cut B-roll items sharing ONE continuous narrator WAV."""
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
    """Add single or cross-scene L-Cut / J-Cut source audio sequence."""
    cur_a_ms = audio_start_ms
    tot = 0.0
    for vis_key, vis_ss_ms, dur_s, zoom in visual_slices:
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


def build_part_items(pid: str, manifest: dict) -> tuple[list[dict], dict[int, Path], list[tuple[float, str, float]]]:
    """Return (timeline_items, narrator_map, sfx_events[(time_s, sfx_name, db)])."""
    entries = manifest[pid]
    items: list[dict] = []
    narr_map: dict[int, Path] = {}
    sfx: list[tuple[float, str, float]] = []

    if pid == "part_00_hook":
        ch = "ch00_hook"
        sfx.append((0.0, "sub_boom.wav", -9.0))
        # Interstellar poem opening (32.80s -> 47.30s = 14.5s exact)
        add_source_block(items, ch, "Interstellar (2014)", "inter_poem", 32800, [
            ("inter_saturn", 145500, 5.5, False),
            ("inter_poem", 38300, 9.0, False),
        ])
        add_pause(items, ch, "inter_poem", 64300, 4.5, zoom=False)
        t_cur = 19.0
        sfx.append((max(0.0, t_cur - 0.15), "sub_boom.wav", -10.5))
        t_cur += add_narrator_block(items, narr_map, ch, entries[0], [
            ("bat_manor", 95000, 4.0, False),
            ("inter_saturn", 174000, 4.0, False),
            ("inc_fold", 64000, 4.0, False),
            ("pres_3acts", 78000, 3.875, False),
        ])
        t_cur += add_narrator_block(items, narr_map, ch, entries[1], [
            ("tdkr_florence", 262000, 4.5, False),
            ("inc_end", 242000, 5.5, False),
            ("plate_caine", 0, 5.5, True),
            ("bat_manor", 110500, 5.75, False),
        ])
        sfx.append((max(0.0, t_cur - 2.2), "cinematic_riser.wav", -11.0))

    elif pid == "part_01_batman":
        ch = "ch01_batman"
        sfx.append((0.0, "sub_boom.wav", -10.0))
        add_narrator_block(items, narr_map, ch, entries[0], [
            ("bat_manor", 95000, 5.0, False),
            ("bat_manor", 100500, 4.5, False),
            ("plate_nolan", 0, 6.0, True),
            ("plate_young", 0, 5.5, True),
            ("bat_fall", 0, 4.0, False),
            ("bat_manor", 110500, 4.0, False),
            ("plate_nolan", 0, 7.375, True),
        ])
        # L-Cut interview: Caine tells Nolan Sunday morning story (39.30s -> 66.30s = 27.0s)
        add_source_block(items, ch, "Interview — Batman Begins", "bat_intv", 39300, [
            ("plate_nolan", 0, 6.5, True),
            ("plate_young", 0, 6.0, True),
            ("bat_intv", 51800, 14.5, False),
        ], gain_db=0.5)
        add_narrator_block(items, narr_map, ch, entries[1], [
            ("plate_young", 0, 5.5, True),
            ("tdkr_grave", 0, 5.0, False),
            ("plate_caine", 0, 5.5, True),
            ("bat_manor", 100500, 4.0, False),
            ("bat_manor", 110500, 4.5, False),
            ("bat_fall", 0, 4.0, False),
            ("plate_young", 0, 5.0, True),
            ("tdkr_florence", 227000, 5.0, False),
            ("bat_manor", 95000, 5.5, False),
            ("bat_manor", 101000, 5.75, False),
        ])
        # Why do we fall? (23.85s -> 31.60s = 7.75s)
        add_source_block(items, ch, "Batman Begins (2005)", "bat_fall", 23850, [
            ("bat_fall", 23850, 7.75, False),
        ])
        # Pause (31.60s -> 34.10s = 2.5s)
        add_pause(items, ch, "bat_fall", 31600, 2.5)
        # Never (34.05s -> 39.80s = 5.75s)
        add_source_block(items, ch, "Batman Begins (2005)", "bat_fall", 34050, [
            ("bat_fall", 34050, 5.75, False),
        ])
        add_narrator_block(items, narr_map, ch, entries[2], [
            ("bat_manor", 95500, 5.0, False),
            ("tdk_tang", 14500, 3.0, False),
            ("plate_caine", 0, 6.0, True),
            ("bat_manor", 111000, 7.625, False),
        ])
        # Some men just want to watch the world burn (64.50s -> 80.75s = 16.25s)
        add_source_block(items, ch, "The Dark Knight (2008)", "tdk_tang", 64500, [
            ("tdk_tang", 64500, 16.25, False),
        ])
        add_narrator_block(items, narr_map, ch, entries[3], [
            ("tdkr_grave", 0, 5.5, False),
            ("bat_manor", 100500, 4.5, False),
            ("plate_caine", 0, 6.875, True),
        ])
        # Alfred leaves Bruce: two clean excerpts from tdkr_leaves
        add_source_block(items, ch, "The Dark Knight Rises (2012)", "tdkr_leaves", 95000, [
            ("tdkr_leaves", 95000, 9.0, False),
        ])
        add_source_block(items, ch, "The Dark Knight Rises (2012)", "tdkr_leaves", 201500, [
            ("tdkr_leaves", 201500, 15.0, False),
        ])
        add_pause(items, ch, "tdkr_grave", 0, 5.5)
        add_narrator_block(items, narr_map, ch, entries[4], [
            ("tdkr_grave", 0, 5.5, False),
            ("tdkr_florence", 227000, 5.5, False),
            ("tdkr_florence", 230000, 5.5, False),
            ("plate_caine", 0, 7.25, True),
        ])
        # Clean Florence sunlit nod (260.00s -> 277.00s = 17.0s)
        add_source_block(items, ch, "The Dark Knight Rises (2012)", "tdkr_florence", 260000, [
            ("tdkr_florence", 260000, 17.0, False),
        ], gain_db=1.0)
        tot_p1 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p1 - 2.2), "cinematic_riser.wav", -11.5))

    elif pid == "part_02_interstellar":
        ch = "ch02_interstellar"
        sfx.append((0.0, "sub_boom.wav", -10.0))
        add_narrator_block(items, narr_map, ch, entries[0], [
            ("inter_saturn", 145000, 5.5, False),
            ("inter_plana", 90000, 5.5, False),
            ("inter_plana", 108000, 6.0, False),
            ("inter_plana", 154000, 6.0, False),
            ("inter_saturn", 173000, 6.5, False),
            ("plate_caine", 0, 5.0, True),
            ("inter_poem", 0, 4.875, False),
        ])
        # Brand Plan A: 189.80s -> 212.80s = 23.0s
        add_source_block(items, ch, "Interstellar (2014)", "inter_plana", 189800, [
            ("inter_plana", 189800, 23.0, False),
        ])
        add_narrator_block(items, narr_map, ch, entries[1], [
            ("inter_saturn", 150000, 5.5, False),
            ("inter_conf", 180000, 5.5, False),
            ("inter_saturn", 212000, 5.5, False),
            ("inter_conf", 205000, 5.5, False),
            ("inter_poem", 65000, 6.0, False),
        ])
        # Dylan Thomas L-Cut montage: 32.80s -> 64.30s = 31.5s
        add_source_block(items, ch, "Interstellar (2014) — Poem L-Cut", "inter_poem", 32800, [
            ("inter_saturn", 146000, 10.0, False),
            ("inter_saturn", 174000, 10.0, False),
            ("inter_poem", 52800, 11.5, False),
        ])
        add_pause(items, ch, "inter_poem", 64300, 4.5)
        add_narrator_block(items, narr_map, ch, entries[2], [
            ("inter_saturn", 214000, 6.0, False),
            ("inter_conf", 143000, 5.5, False),
            ("inter_conf", 185000, 6.0, False),
            ("inter_conf", 208000, 6.0, False),
            ("plate_caine", 0, 5.5, True),
            ("inter_conf", 148000, 5.375, False),
        ])
        # Hospital confession: 45.50s -> 61.50s = 16.0s
        add_source_block(items, ch, "Interstellar (2014)", "inter_conf", 45500, [
            ("inter_conf", 45500, 16.0, False),
        ], gain_db=1.5)
        add_pause(items, ch, "inter_conf", 142000, 6.0)
        add_narrator_block(items, narr_map, ch, entries[3], [
            ("plate_topher", 0, 6.5, True),
            ("inter_saturn", 148000, 5.5, False),
            ("plate_caine", 0, 5.5, True),
            ("inter_poem", 64500, 4.625, False),
        ])
        tot_p2 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p2 - 2.2), "cinematic_riser.wav", -11.5))

    elif pid == "part_03_inception":
        ch = "ch03_inception"
        sfx.append((0.0, "sub_boom.wav", -10.5))
        add_narrator_block(items, narr_map, ch, entries[0], [
            ("inc_paris", 12000, 5.0, False),
            ("inc_fold", 64000, 6.0, False),
            ("inc_fold", 77000, 6.0, False),
            ("inc_paris", 16000, 5.0, False),
            ("plate_caine", 0, 5.5, True),
            ("inc_fold", 92000, 5.25, False),
        ])
        # Miles & Cobb Paris: 108.50s -> 122.00s = 13.5s
        add_source_block(items, ch, "Inception (2010)", "inc_paris", 108500, [
            ("inc_paris", 108500, 13.5, False),
        ])
        add_narrator_block(items, narr_map, ch, entries[1], [
            ("inc_fold", 65000, 5.5, False),
            ("plate_nolan", 0, 6.0, True),
            ("plate_caine", 0, 6.0, True),
            ("inc_end", 166000, 5.875, False),
        ])
        # 2018 Film4 Q&A L-Cut into Airport Homecoming (70.50s -> 96.50s = 26.0s)
        add_source_block(items, ch, "Film4 Q&A (2018) — L-Cut", "inc_qa", 70500, [
            ("inc_qa", 70500, 17.5, False),
            ("inc_end", 166000, 8.5, False),
        ], gain_db=0.5)
        add_pause(items, ch, "inc_end", 203000, 4.5)
        add_narrator_block(items, narr_map, ch, entries[2], [
            ("inc_end", 240000, 6.0, False),
            ("inc_end", 170000, 6.0, False),
            ("inc_end", 245000, 6.5, False),
            ("inc_fold", 66000, 6.0, False),
            ("plate_nolan", 0, 6.0, True),
            ("inc_end", 250000, 6.5, False),
        ])
        # Welcome home + garden reunion (138.00->143.50 + 212.00->227.00)
        add_source_block(items, ch, "Inception (2010)", "inc_end", 138000, [
            ("inc_end", 138000, 5.5, False),
        ])
        add_source_block(items, ch, "Inception (2010)", "inc_end", 212000, [
            ("inc_end", 212000, 15.0, False),
        ])
        add_pause(items, ch, "inc_end", 244000, 4.5)
        tot_p3 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p3 - 1.5), "soft_chime_swell.wav", -11.0))

    elif pid == "part_04_prestige":
        ch = "ch04_prestige"
        sfx.append((0.0, "sub_boom.wav", -10.5))
        add_narrator_block(items, narr_map, ch, entries[0], [
            ("pres_3acts", 16000, 6.0, False),
            ("pres_3acts", 56000, 5.0, False),
            ("pres_3acts", 76000, 6.0, False),
            ("pres_angier", 192000, 6.0, False),
            ("pres_3acts", 84000, 5.5, False),
            ("plate_caine", 0, 5.5, True),
            ("pres_angier", 244000, 5.5, False),
            ("pres_3acts", 28000, 5.75, False),
        ])
        # Cutter Three Acts (0.00->14.00 = 14.0s + 102.00->124.00 = 22.0s)
        add_source_block(items, ch, "The Prestige (2006)", "pres_3acts", 0, [
            ("pres_3acts", 0, 14.0, False),
        ])
        add_source_block(items, ch, "The Prestige (2006)", "pres_3acts", 102000, [
            ("pres_3acts", 102000, 8.0, False),
            ("pres_3acts", 77000, 5.0, False),
            ("pres_3acts", 115000, 9.0, False),
        ])
        add_pause(items, ch, "pres_3acts", 88000, 4.0)
        add_narrator_block(items, narr_map, ch, entries[1], [
            ("plate_hugh", 0, 6.5, True),
            ("pres_3acts", 28000, 5.5, False),
            ("plate_caine", 0, 6.0, True),
            ("pres_angier", 195000, 5.5, False),
            ("pres_angier", 245000, 5.5, False),
            ("pres_3acts", 17000, 4.875, False),
        ])
        # Cutter & Angier: 75.50s -> 96.00s = 20.5s
        add_source_block(items, ch, "The Prestige (2006)", "pres_angier", 75500, [
            ("pres_angier", 75500, 20.5, False),
        ])
        add_pause(items, ch, "pres_angier", 244000, 4.0)
        tot_p4 = sum(c["duration_s"] for c in items)
        sfx.append((max(0.0, tot_p4 - 2.2), "cinematic_riser.wav", -11.5))

    elif pid == "part_05_tenet":
        ch = "ch05_tenet"
        sfx.append((0.0, "sub_boom.wav", -10.0))
        add_narrator_block(items, narr_map, ch, entries[0], [
            ("tenet_lunch", 0, 5.5, False),
            ("tenet_lunch", 5000, 5.0, False),
            ("tenet_lunch", 20000, 4.5, False),
            ("plate_caine", 0, 6.0, True),
            ("bat_manor", 95000, 5.5, False),
            ("inc_end", 242000, 6.0, False),
            ("tenet_lunch", 1000, 6.0, False),
        ])
        # Tenet London Club closing exchange: 152.50s -> 172.50s = 20.0s
        add_source_block(items, ch, "Tenet (2020)", "tenet_lunch", 152500, [
            ("tenet_lunch", 152500, 20.0, False),
        ])
        add_pause(items, ch, "plate_caine", 0, 6.0, zoom=True)
        add_narrator_block(items, narr_map, ch, entries[1], [
            ("plate_nolan", 0, 6.5, True),
            ("tdkr_florence", 262000, 5.5, False),
            ("inter_saturn", 148000, 5.5, False),
            ("plate_nolan", 0, 6.5, True),
            ("inc_fold", 66000, 5.5, False),
            ("pres_3acts", 78000, 5.5, False),
            ("plate_young", 0, 6.0, True),
            ("plate_caine", 0, 6.0, True),
            ("tdkr_grave", 0, 5.625, False),
        ])
        # Authentic L-Cut Archive Caine tribute (ZERO ITN bug visuals -> plate_young & plate_caine!)
        add_source_block(items, ch, "Archival Tribute — L-Cut", "trib_arch", 205500, [
            ("plate_young", 0, 9.0, True),
        ], gain_db=0.5)
        add_source_block(items, ch, "Film4 Q&A (2018) — L-Cut", "inc_qa", 93800, [
            ("plate_caine", 0, 3.25, True),
        ], gain_db=0.5)
        # Visual memory weave (7.5s pause across all 5 films)
        add_pause(items, ch, "tdkr_florence", 262000, 2.5)
        add_pause(items, ch, "inter_poem", 64300, 2.5)
        add_pause(items, ch, "inc_end", 245000, 2.5)
        add_narrator_block(items, narr_map, ch, entries[2], [
            ("tenet_lunch", 5000, 5.0, False),
            ("plate_caine", 0, 6.375, True),
        ])

    elif pid == "part_06_ending":
        ch = "ch06_ending"
        sfx.append((0.0, "sub_boom.wav", -10.5))
        add_narrator_block(items, narr_map, ch, entries[0], [
            ("plate_young", 0, 5.5, True),
            ("bat_manor", 110500, 4.5, False),
            ("inter_saturn", 148000, 5.5, False),
            ("inc_end", 242000, 5.0, False),
            ("tdkr_florence", 265000, 5.375, False),
        ])
        # Cross-Film L-Cut Audio Mosaic (Caine echoes over serene B-roll)
        add_source_block(items, ch, "Mosaic — Batman Begins", "bat_fall", 28200, [
            ("bat_manor", 95500, 3.375, False),
        ])
        add_source_block(items, ch, "Mosaic — Batman Never", "bat_fall", 38100, [
            ("bat_manor", 111000, 1.5, False),
        ])
        add_source_block(items, ch, "Mosaic — Interstellar", "inter_poem", 42300, [
            ("inter_saturn", 212000, 4.75, False),
        ])
        add_source_block(items, ch, "Mosaic — Inception", "inc_qa", 87900, [
            ("inc_end", 248000, 5.75, False),
        ])
        add_source_block(items, ch, "Mosaic — Tenet", "tenet_lunch", 170500, [
            ("tdkr_florence", 271000, 2.5, False),
        ])
        add_pause(items, ch, "plate_caine", 0, 8.5, zoom=True)
        add_narrator_block(items, narr_map, ch, entries[1], [
            ("plate_caine", 0, 4.625, True),
        ])

    return items, narr_map, sfx


def overlay_sfx_and_master_fade(
    wav_path: Path,
    sfx_events: list[tuple[float, str, float]],
    *,
    fade_in_s: float = 0.0,
    fade_out_s: float = 0.0,
) -> None:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0
    n_tot = len(arr)

    for t_s, name, gain_db in sfx_events:
        sp = SFX_DIR / name
        if not sp.is_file():
            continue
        with wave.open(str(sp), "rb") as sw:
            s_raw = sw.readframes(sw.getnframes())
        s_mono = np.frombuffer(s_raw, dtype=np.int16).astype(np.float32) / 32768.0
        lin = 10.0 ** (gain_db / 20.0)
        s_ste = np.column_stack([s_mono * lin, s_mono * lin])
        i0 = max(0, int(round(t_s * sr)))
        take = min(len(s_ste), n_tot - i0)
        if take > 0:
            arr[i0 : i0 + take] += s_ste[:take]

    if fade_in_s > 0:
        fi = min(int(fade_in_s * sr), n_tot)
        arr[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fade_out_s > 0:
        fo = min(int(fade_out_s * sr), n_tot)
        arr[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    # Soft limiter prevent clipping
    peak = float(np.max(np.abs(arr)))
    if peak > 0.94:
        arr *= 0.92 / peak
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    tmp = wav_path.with_suffix(".sfx_tmp.wav")
    with wave.open(str(tmp), "wb") as ow:
        ow.setnchannels(2)
        ow.setsampwidth(2)
        ow.setframerate(sr)
        ow.writeframes(pcm.tobytes())
    tmp.replace(wav_path)


def main():
    manifest = json.loads((BASE / "narrator_all_manifest.json").read_text(encoding="utf-8"))
    parts = [
        ("part_00_hook", NORM_MUSIC / "score_part_00.wav", -20.5, -36.0, -13.5, 1.2, 0.0),
        ("part_01_batman", NORM_MUSIC / "score_part_01.wav", -21.0, -36.0, -14.0, 0.0, 0.0),
        ("part_02_interstellar", NORM_MUSIC / "score_part_02.wav", -20.5, -36.0, -13.5, 0.0, 0.0),
        ("part_03_inception", NORM_MUSIC / "score_part_03.wav", -21.0, -36.0, -14.0, 0.0, 0.0),
        ("part_04_prestige", NORM_MUSIC / "score_part_04.wav", -21.5, -36.0, -14.5, 0.0, 0.0),
        ("part_05_tenet", NORM_MUSIC / "score_part_05.wav", -20.5, -36.0, -13.5, 0.0, 0.0),
        ("part_06_ending", NORM_MUSIC / "score_part_06.wav", -20.0, -36.0, -13.0, 0.0, 3.0),
    ]

    summary = []
    for pid, mus, m_nar, m_src, m_pau, fi_s, fo_s in parts:
        pdir = PARTS_DIR / pid
        out_dir = pdir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        items, narr_map, sfx = build_part_items(pid, manifest)
        tl = build_scripted_memorial_timeline(items, fps="24", width=1920, height=1080)
        tl_path = out_dir / "timeline.json"
        tl.save(tl_path)

        wav_out = out_dir / "memorial_audio.wav"
        counts = assemble_memorial_audio(
            tl,
            narr_map,
            wav_out,
            sample_rate=24000,
            crossfade_ms=50,
            pause_attenuate_db=-10.0,
            music_path=mus,
            music_narrator_db=m_nar,
            music_source_db=m_src,
            music_pause_db=m_pau,
        )
        overlay_sfx_and_master_fade(wav_out, sfx, fade_in_s=fi_s, fade_out_s=fo_s)
        dur_s = counts["total_samples"] / 24000.0
        print(f"{pid}: {len(tl.clips)} clips, {tl.total_frames} frames ({dur_s:.3f}s), samples={counts['total_samples']}/{counts['expected_samples']}")
        summary.append({"part_id": pid, "clips": len(tl.clips), "frames": tl.total_frames, "duration_s": round(dur_s, 3)})

    (BASE / "parts_timeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tot_s = sum(x["duration_s"] for x in summary)
    print(f"ALL 7 TIMELINES & AUDIO MIXES BUILT. TOTAL RUNTIME: {tot_s:.2f}s ({tot_s/60:.2f} min)")


if __name__ == "__main__":
    main()
