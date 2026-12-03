"""Tests for Phase A: multi-mode profiles, dynamic pacing, soft face balance, shot rhythm, monotonic review, micro-zoom."""
from fractions import Fraction
import math
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from movie_editor.chapters import Chapter
from movie_editor.folders import apply_folder_locks, parse_folder
from movie_editor.match.assign import Assigner, FootagePool, PoolShot
from movie_editor.modes import MODE_NAMES, get_mode
from movie_editor.render import RenderSettings, render_timeline, verify_clip
from movie_editor.script.visual_plan import Beat, parse_answer
from movie_editor.segmentation import plan_clips
from movie_editor.srt import Cue, SrtDocument
from movie_editor.stages import _estimate_shot_size
from movie_editor.synthetic import lorem_script, text_to_cues
from movie_editor.timebase import ms_to_frame
from movie_editor.timeline import Timeline, TimelineClip, build_timeline

from test_match import CONCEPTS, DIM, beats_for, embed_texts, make_pool, timeline

FPS = Fraction(24)


def test_all_modes_load_cleanly():
    assert set(MODE_NAMES) == {"top15", "review", "cinematic", "classic", "doc_external", "memorial"}
    for name in MODE_NAMES:
        profile = get_mode(name)
        assert profile.name == name
        assert profile.segmentation.min_ms <= profile.segmentation.pref_low_ms <= profile.segmentation.pref_high_ms <= profile.segmentation.max_ms
        assert profile.match.w_rel > 0
        assert "JSON" in profile.system_prompt
    with pytest.raises(ValueError):
        get_mode("nonexistent")


def test_dynamic_pacing_and_clause_pause_attraction():
    for mode_name in ("top15", "review"):
        cfg = get_mode(mode_name).segmentation
        cues = text_to_cues(lorem_script(3.0, chapters=1, seed=7), seed=7)
        total = ms_to_frame(cues[-1].end_ms, FPS)
        spans, warnings = plan_clips(total, cues, FPS, cfg)
        assert not warnings
        avg_s = sum(s.frames for s in spans) / len(spans) / float(FPS)
        assert 2.0 <= avg_s <= 3.5, f"{mode_name} avg_s={avg_s}"
        min_f, max_f, _, _ = cfg.frame_bounds(FPS)
        assert all(min_f <= s.frames <= max_f for s in spans)

    # Clause comma & pause attraction
    cfg = get_mode("top15").segmentation
    cues = [
        Cue(1, 0, 1900, "She walked into the room,"),
        Cue(2, 2300, 4600, "looking straight at the producer."),
        Cue(3, 5000, 7400, "Then the studio suspended her."),
    ]
    total = ms_to_frame(7400, FPS)
    spans, _ = plan_clips(total, cues, FPS, cfg)
    assert len(spans) >= 2
    first_cut_ms = spans[0].end_frame * 1000 / float(FPS)
    # Pause midpoint is 2100ms, cue 1 end is 1900ms — cut should snap near the comma/pause rather than free mid-speech
    assert 1700 <= first_cut_ms <= 2400


def test_unlabelled_shots_not_penalized_as_wrong_person():
    # Shot 0: labelled Rita Hayworth (used up quickly)
    # Shots 1..20: unlabelled "stage" shots in Rita's folder (same star, face just wasn't tagged)
    # Shots 21..80: varied off-topic shots so median normalization behaves realistically
    # Shots 81..100: labelled "Other Star" (must still be penalized!)
    other_concepts = ["office", "street", "kiss", "court", "crowd"]
    spec = (
        [(1, "stage", ["Rita Hayworth"], [], 7000, 0)]
        + [(1, "stage", [], [], 7000, i + 1) for i in range(20)]
        + [(1, other_concepts[i % 5], [], [], 7000, 30 + i) for i in range(60)]
        + [(2, "stage", ["Other Star"], [], 7000, 100 + i) for i in range(20)]
    )
    pool = make_pool(spec)
    for s in pool.shots:
        s.folder = "12 - Rita Hayworth" if s.source_id == 1 else "02 - Other Star"
    tl = timeline(0.8)
    beats = beats_for(tl, lambda f: ("stage", ["Rita Hayworth"], []))
    for b in beats:
        b.folders = ["12 - Rita Hayworth"]
    cfg = get_mode("top15").match
    stats = Assigner(tl, beats, pool, embed_texts, config=cfg).run()
    assert stats.placeholders == 0
    unlabelled_clips = [c for c in tl.clips if c.shot_id and 1 <= c.shot_id <= 20]
    assert len(unlabelled_clips) >= 8
    # Unlabelled shots in the right folder must NOT receive -0.5 wrong_person_penalty
    assert all(c.match_score is not None and c.match_score > 0.35 for c in unlabelled_clips)
    assert stats.low_confidence == 0


def test_soft_face_balance_and_scene_focus():
    # Shot 0: labelled Star, terrible visual match ("office" vs query "stage")
    # Shots 1..10: unlabelled, exact visual match ("stage")
    # Shots 11..40: background "crowd"/"court" shots so p50 < p99.5 in _normalise
    spec = (
        [(1, "office", ["Star"], [], 7000, 0)]
        + [(1, "stage", [], [], 7000, i + 1) for i in range(10)]
        + [(1, "crowd" if i % 2 == 0 else "court", [], [], 7000, 20 + i) for i in range(30)]
    )
    pool = make_pool(spec)
    tl = timeline(0.3)
    beats = beats_for(tl, lambda f: ("stage", ["Star"], []))
    for b in beats:
        b.visual_focus = "scene"
    cfg = get_mode("top15").match
    Assigner(tl, beats, pool, embed_texts, config=cfg).run()
    # In visual_focus="scene" and soft face mode, the terrible-match face shot must NOT beat great scene shots
    assert all(c.shot_id != 0 for c in tl.clips)


def _equal_concept_pool(concept: str, n_match: int, n_bg: int, seed: int = 11) -> FootagePool:
    """Create n_match shots with identical cosine ~0.90 to `concept` (but pairwise <0.90 so not duplicates) + n_bg off-topic."""
    rng = np.random.default_rng(seed)
    base = CONCEPTS[concept]
    bg = CONCEPTS["office" if concept != "office" else "crowd"]
    shots, rows = [], []
    for i in range(n_match + n_bg):
        start = 10_000 + i * 7000
        ortho = rng.normal(size=DIM)
        ortho -= np.dot(ortho, base) * base
        ortho /= np.linalg.norm(ortho)
        if i < n_match:
            v = 0.90 * base + math.sqrt(1 - 0.90**2) * ortho
        else:
            v = bg + rng.normal(scale=0.1, size=DIM)
            v /= np.linalg.norm(v)
        kf_rows, kf_times = [], []
        for frac in (0.2, 0.5, 0.8):
            rows.append(v.astype(np.float32))
            kf_rows.append(len(rows) - 1)
            kf_times.append(int(start + frac * 7000))
        shots.append(PoolShot(i, 1, "film1.mp4", "Film 1", start, start + 7000, frozenset(), 0.8,
                              i, frozenset(), False, kf_rows, kf_times))
    return FootagePool(shots, np.array(rows, dtype=np.float32))


def test_shot_size_estimation_and_rhythm_penalty():
    assert _estimate_shot_size([], 216) == "wide"
    assert _estimate_shot_size([SimpleNamespace(h=80)], 216) == "close-up"
    assert _estimate_shot_size([SimpleNamespace(h=40)], 216) == "medium"
    assert _estimate_shot_size([SimpleNamespace(h=20)], 216) == "wide"

    pool = _equal_concept_pool("stage", 30, 40, seed=11)
    for i, s in enumerate(pool.shots):
        s.shot_size = "close-up" if i % 2 == 0 else "medium"
    tl = timeline(0.8)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    cfg = get_mode("top15").match
    Assigner(tl, beats, pool, embed_texts, config=cfg).run()
    by_id = {s.shot_id: s.shot_size for s in pool.shots}
    assigned = [c for c in tl.clips if c.status == "assigned"]
    assert len(assigned) == len(tl.clips)
    consec_cu = sum(
        1 for a, b in zip(assigned, assigned[1:])
        if by_id[a.shot_id] == "close-up" and by_id[b.shot_id] == "close-up"
    )
    assert consec_cu <= 2


def test_motion_scoring_and_micro_zoom_flag():
    pool = _equal_concept_pool("stage", 30, 30, seed=19)
    for i, s in enumerate(pool.shots):
        s.source_id = i + 1
        s.source_path = f"film{i + 1}.mp4"
        s.film_label = f"Film {i + 1}"
        if i < 15:
            s.flags = frozenset({"static"})
            s.motion = 0.2
        else:
            s.motion = 5.0
    pool.__post_init__()
    tl = timeline(0.3)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    cfg = get_mode("top15").match
    Assigner(tl, beats, pool, embed_texts, config=cfg).run()
    # Active-motion shots should dominate early picks over static shots
    active_picks = sum(1 for c in tl.clips[:5] if c.shot_id is not None and 15 <= c.shot_id < 30)
    assert active_picks >= 4

    # Now force static shots only and check micro_zoom flag
    pool_static = _equal_concept_pool("stage", 25, 0, seed=21)
    for s in pool_static.shots:
        s.flags = frozenset({"static"})
    tl2 = timeline(0.3)
    Assigner(tl2, beats_for(tl2, lambda f: ("stage", [], [])), pool_static, embed_texts, config=cfg).run()
    assigned2 = [c for c in tl2.clips if c.status == "assigned"]
    assert assigned2 and all(c.micro_zoom for c in assigned2)


def test_transition_teaser_unlocks_to_next_chapter():
    groups = [parse_folder(n) for n in ["12 - Rita Hayworth", "11 - Paul Robeson"]]
    chapters = [
        Chapter(1, 12, "12. Rita Hayworth", 0),
        Chapter(2, 11, "11. Paul Robeson", 10_000),
    ]
    beats = [
        Beat(1, "ch12", 0, 4000, 1, 1, "Rita Hayworth fought Columbia.", ["Rita Hayworth"], [], ["q"]),
        Beat(2, "ch12", 4000, 7000, 2, 2, "But the next star confronted something deeper.", ["Rita Hayworth"], [], ["q"]),
        Beat(3, "ch12", 7000, 10_000, 3, 3, "He refused to keep portraying stereotypes.", ["Rita Hayworth"], [], ["q"]),
        Beat(4, "ch11", 10_000, 14_000, 4, 4, "Number 11, Paul Robeson.", ["Paul Robeson"], [], ["q"]),
    ]
    apply_folder_locks(beats, chapters, groups)
    assert beats[0].folders == ["12 - Rita Hayworth"]
    assert beats[1].folders == ["11 - Paul Robeson"]
    assert beats[2].folders == ["11 - Paul Robeson"]
    assert "Rita Hayworth" not in beats[1].persons
    assert "Rita Hayworth" not in beats[2].persons

    # Also test explicit transition_to_next from parse_answer
    ans = '{"chapter_persons": ["Rita Hayworth"], "beats": [{"cues": [1, 1], "queries": ["q"]}, {"cues": [2, 2], "transition_to_next": true, "visual_focus": "scene", "queries": ["q2"]}]}'
    cues = [Cue(1, 0, 2000, "Rita worked hard."), Cue(2, 2000, 4000, "Coming up next, a pioneer.")]
    parsed, _ = parse_answer(ans, cues, chapters[0], [], 1)
    assert parsed[0].persons == ["Rita Hayworth"]
    assert parsed[1].transition_to_next is True
    assert parsed[1].visual_focus == "scene"
    assert parsed[1].persons == []


def test_review_mode_monotonic_ordering():
    # Single film with 40 sequential shots; concepts loop so semantic match alone wouldn't order them
    concepts = ["stage", "office", "street", "court"]
    spec = [(1, concepts[i % 4], [], [], 7000, i) for i in range(40)]
    pool = make_pool(spec)
    total_dur = 40 * 7000 + 10_000
    for s in pool.shots:
        s.source_duration_ms = total_dur
        pool.embeddings[s.kf_rows] = CONCEPTS[concepts[s.shot_id % 4]]

    tl = timeline(1.2)
    beats = beats_for(tl, lambda f: (concepts[int(f * 16) % 4], [], []))
    cfg = get_mode("review").match
    Assigner(tl, beats, pool, embed_texts, config=cfg).run()
    starts = [c.source_start_ms for c in tl.clips if c.status == "assigned"]
    forward = sum(1 for a, b in zip(starts, starts[1:]) if b > a)
    ratio = forward / max(1, len(starts) - 1)
    assert ratio >= 0.75, f"expected chronological forward ratio >= 0.75, got {ratio:.2f}"


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
def test_render_micro_zoom_exact_frames(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=10",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src),
    ], check=True)
    clip = TimelineClip(1, "0001_ch01.mp4", "ch01", 0, 72, "test", str(src), 1000,
                        status="assigned", micro_zoom=True)
    tl = Timeline(FPS, 320, 180, 72, [clip])
    settings = RenderSettings(FPS, 320, 180, crf=30, preset="ultrafast", threads_per_job=2)
    report = render_timeline(tl, tmp_path, settings, workers=1, progress=lambda _: None)
    assert report["ok"] == 1 and report["failed"] == 0, report
    check = verify_clip(tmp_path / "clips" / clip.filename, 72, settings, decode=True)
    assert check.ok, check.problems
