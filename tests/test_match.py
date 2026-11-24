from fractions import Fraction

import numpy as np
import pytest

from movie_editor.match.assign import Assigner, FootagePool, MatchConfig, PoolShot
from movie_editor.script.visual_plan import Beat
from movie_editor.srt import SrtDocument
from movie_editor.synthetic import lorem_script, text_to_cues
from movie_editor.timebase import frame_to_ms, ms_to_frame
from movie_editor.timeline import build_timeline

FPS = Fraction(24)
DIM = 48
RNG = np.random.default_rng(0)
CONCEPTS = {name: v / np.linalg.norm(v) for name, v in
            ((n, RNG.normal(size=DIM)) for n in ["stage", "office", "street", "kiss", "court", "crowd"])}


def embed_texts(queries):
    return np.stack([CONCEPTS[q] for q in queries]).astype(np.float32)


def make_pool(spec, seed=1):
    """spec: list of (source_id, concept, persons, flags, length_ms, scene_group)"""
    rng = np.random.default_rng(seed)
    shots, rows = [], []
    t = {}
    for i, (src, concept, persons, flags, length, group) in enumerate(spec):
        start = t.get(src, 10_000)
        t[src] = start + length
        kf_rows, kf_times = [], []
        for frac in (0.2, 0.5, 0.8):
            v = CONCEPTS[concept] + rng.normal(scale=0.35, size=DIM) / np.sqrt(DIM) * 3
            rows.append(v / np.linalg.norm(v))
            kf_rows.append(len(rows) - 1)
            kf_times.append(int(start + frac * length))
        shots.append(PoolShot(i, src, f"film{src}.mp4", f"Film {src}", start, start + length, frozenset(flags), 0.8,
                              group, frozenset(p.lower() for p in persons), bool(persons), kf_rows, kf_times))
    return FootagePool(shots, np.array(rows, dtype=np.float32))


def timeline(minutes=2.0, seed=3):
    cues = text_to_cues(lorem_script(minutes, chapters=1, seed=seed), seed=seed)
    doc = SrtDocument(cues)
    return build_timeline(doc, FPS, ms_to_frame(doc.end_ms, FPS), 320, 180)


def beats_for(tl, plan):
    """plan: function(position fraction) -> (query, persons, films)"""
    beats = []
    total_ms = frame_to_ms(tl.total_frames, FPS)
    step = 10_000
    for k, start in enumerate(range(0, total_ms, step)):
        q, persons, films = plan(start / total_ms)
        beats.append(Beat(k + 1, "ch01", start, min(total_ms, start + step), 0, 0, "", persons, films, [q]))
    return beats


def windows_by_source(tl):
    out = {}
    for c in tl.clips:
        if c.status == "assigned":
            end = c.source_start_ms + c.frames * 1000 / 24
            out.setdefault(c.source_path, []).append((c.source_start_ms, end))
    return out


def assert_no_overlap(tl):
    for intervals in windows_by_source(tl).values():
        intervals.sort()
        for (s1, e1), (s2, e2) in zip(intervals, intervals[1:]):
            assert e1 <= s2


def test_strict_no_repeat_and_relevance():
    spec = [(s, c, [], [], 7000, i // 4) for i, (s, c) in enumerate(
        (src, concept) for concept in CONCEPTS for src in (1, 2, 3) for _ in range(8))]
    pool = make_pool(spec)
    tl = timeline(2.0)
    beats = beats_for(tl, lambda f: (["stage", "office", "street"][int(f * 3) % 3], [], []))
    stats = Assigner(tl, beats, pool, embed_texts).run()
    assert stats.placeholders == 0
    shot_ids = [c.shot_id for c in tl.clips]
    assert len(shot_ids) == len(set(shot_ids))
    assert_no_overlap(tl)
    by_id = {s.shot_id: s for s in pool.shots}
    concept_of = {i: spec[i][1] for i in range(len(spec))}
    hits = 0
    for c in tl.clips:
        beat = next(b for b in beats if b.beat_id == c.beat_id)
        hits += concept_of[c.shot_id] == beat.queries[0]
        shot = by_id[c.shot_id]
        assert shot.start_ms + 160 <= c.source_start_ms or c.confidence == "spans_cut"
    assert hits / len(tl.clips) > 0.9


def test_not_enough_footage_gives_placeholders_not_repeats():
    pool = make_pool([(1, "stage", [], [], 6000, i) for i in range(5)])
    tl = timeline(1.0)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    stats = Assigner(tl, beats, pool, embed_texts).run()
    assert stats.assigned == 5
    assert stats.placeholders == len(tl.clips) - 5
    assert all(c.confidence == "missing" for c in tl.clips if c.status == "placeholder")


def test_excluded_flags_never_used():
    spec = [(1, "stage", [], ["black"], 7000, 0)] * 10 + [(1, "office", [], [], 7000, i + 1) for i in range(60)]
    pool = make_pool(spec)
    tl = timeline(1.5)
    Assigner(tl, beats_for(tl, lambda f: ("stage", [], [])), pool, embed_texts).run()
    assert all(c.shot_id >= 10 for c in tl.clips if c.status == "assigned")


def test_person_and_film_priority():
    spec = ([(1, "stage", ["Rita Hayworth"], [], 7000, i) for i in range(40)]
            + [(2, "stage", ["Someone Else"], [], 7000, i) for i in range(40)]
            + [(3, "stage", [], [], 7000, i) for i in range(40)])
    pool = make_pool(spec)
    tl = timeline(1.5)
    Assigner(tl, beats_for(tl, lambda f: ("stage", ["Rita Hayworth"], [])), pool, embed_texts).run()
    rita = sum(1 for c in tl.clips if c.film == "Film 1")
    assert rita == len(tl.clips)

    tl2 = timeline(1.5)
    Assigner(tl2, beats_for(tl2, lambda f: ("stage", [], ["Film 3"])), pool, embed_texts).run()
    assert sum(1 for c in tl2.clips if c.film == "Film 3") == len(tl2.clips)


def test_scarce_footage_reserved_for_clips_that_need_it():
    # 'court' shots are rare. Early clips want 'crowd' (plenty) but court shots are also decent for them.
    spec = ([(1, "court", [], [], 7000, i) for i in range(4)]
            + [(2, "crowd", [], [], 7000, i) for i in range(80)])
    pool = make_pool(spec)
    blend = CONCEPTS["crowd"] * 0.6 + CONCEPTS["court"] * 0.8
    CONCEPTS["crowdish"] = blend / np.linalg.norm(blend)
    tl = timeline(1.5)
    n = len(tl.clips)
    beats = beats_for(tl, lambda f: ("court", [], []) if f > 0.85 else ("crowdish", [], []))
    Assigner(tl, beats, pool, embed_texts).run()
    late = [c for c in tl.clips if c.beat_id == beats[-1].beat_id]
    court_ids = set(range(4))
    assert sum(1 for c in late if c.shot_id in court_ids) >= min(len(late), 3)
    del CONCEPTS["crowdish"]
    assert n > 10


def test_locked_clip_kept_and_shot_not_reused():
    spec = [(1, "stage", [], [], 7000, i) for i in range(80)]
    pool = make_pool(spec)
    tl = timeline(1.0)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    Assigner(tl, beats, pool, embed_texts).run()
    locked = tl.clips[2]
    locked.locked = True
    kept = (locked.shot_id, locked.source_start_ms)
    Assigner(tl, beats, pool, embed_texts).run()
    assert (locked.shot_id, locked.source_start_ms) == kept
    assert [c.shot_id for c in tl.clips].count(kept[0]) == 1


def test_neighbours_avoid_same_scene_when_possible():
    spec = [(src, "stage", [], [], 7000, i // 6) for src in (1, 2) for i in range(60)]
    pool = make_pool(spec)
    tl = timeline(1.5)
    Assigner(tl, beats_for(tl, lambda f: ("stage", [], [])), pool, embed_texts).run()
    same = sum(1 for a, b in zip(tl.clips, tl.clips[1:]) if a.film == b.film and a.scene_group == b.scene_group)
    assert same <= len(tl.clips) // 10


def test_short_shots_span_cuts_without_overlap():
    spec = [(1, "kiss", [], [], 1800, i) for i in range(120)]
    pool = make_pool(spec)
    tl = timeline(1.0)
    Assigner(tl, beats_for(tl, lambda f: ("kiss", [], [])), pool, embed_texts).run()
    assigned = [c for c in tl.clips if c.status == "assigned"]
    assert assigned and all(c.confidence in ("spans_cut", "low") for c in assigned)
    assert_no_overlap(tl)


def test_same_image_with_different_captions_used_once():
    # 10 shots of the same still photo (identical perceptual hash, different captions -> embeddings differ)
    pool = make_pool([(1, "stage", [], [], 7000, i) for i in range(60)])
    for i, shot in enumerate(pool.shots):
        shot.phashes = [0x5A5A5A5A5A5A5A5A ^ (1 if i < 10 else (i * 0x9E3779B97F4A7C15) & ((1 << 63) - 1))] * 3
    tl = timeline(1.5)
    Assigner(tl, beats_for(tl, lambda f: ("stage", [], [])), pool, embed_texts).run()
    used_copies = sum(1 for c in tl.clips if c.shot_id < 10)
    assert used_copies <= 1


def test_alternatives_are_unused_shots():
    pool = make_pool([(1, "stage", [], [], 7000, i) for i in range(100)])
    tl = timeline(1.0)
    Assigner(tl, beats_for(tl, lambda f: ("stage", [], [])), pool, embed_texts).run()
    used = {c.shot_id for c in tl.clips}
    for c in tl.clips:
        assert 1 <= len(c.alternatives) <= 5
        assert all(a["shot_id"] not in used for a in c.alternatives)
