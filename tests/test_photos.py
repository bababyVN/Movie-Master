import json
from fractions import Fraction

import cv2
import numpy as np
import pytest

from movie_editor.indexing.pipeline import PHOTO_MS, index_sources
from movie_editor.library import Library
from movie_editor.match.assign import Assigner, MatchConfig
from movie_editor.media import collect_sources, run_tool
from movie_editor.render import RenderSettings, build_photo_command, verify_clip
from movie_editor.stages import photo_persons

from test_match import beats_for, embed_texts, make_pool, timeline


def _photos(n, concept, persons, first_source=100):
    return [(first_source + i, concept, persons, ["photo"], PHOTO_MS, 500 + i) for i in range(n)]


def _photo_count(tl, pool):
    photo_paths = {s.source_path for s in pool.shots if "photo" in s.flags}
    return sum(1 for c in tl.clips if c.source_path in photo_paths)


def test_footage_beats_equally_good_photos():
    pool = make_pool([(1, "stage", [], [], 7000, i) for i in range(80)] + _photos(40, "stage", []))
    tl = timeline(1.5)
    Assigner(tl, beats_for(tl, lambda f: ("stage", [], [])), pool, embed_texts).run()
    assert _photo_count(tl, pool) == 0


def test_photos_fill_a_person_gap_but_stay_under_the_cap():
    # Nobody filmed "Dalton Trumbo"; only photos of him exist. The first half of the video talks about him.
    pool = make_pool([(1, "stage", [], [], 7000, i) for i in range(120)] + _photos(30, "court", ["Dalton Trumbo"]))
    tl = timeline(2.0)
    beats = beats_for(tl, lambda f: ("court", ["Dalton Trumbo"], []) if f < 0.5 else ("stage", [], []))
    stats = Assigner(tl, beats, pool, embed_texts).run()
    limit = int(0.10 * len(tl.clips))
    assert stats.photos == _photo_count(tl, pool) == limit > 0
    assert stats.placeholders == 0
    photo_paths = {s.source_path for s in pool.shots if "photo" in s.flags}
    picked = [i for i, c in enumerate(tl.clips) if c.source_path in photo_paths]
    assert all(i < len(tl.clips) * 0.55 for i in picked)  # only where the photos are on topic
    assert all(b - a > 1 for a, b in zip(picked, picked[1:]))  # never two photos in a row


def test_cap_can_be_raised():
    pool = make_pool([(1, "stage", [], [], 7000, i) for i in range(120)] + _photos(30, "court", ["Dalton Trumbo"]))
    tl = timeline(2.0)
    beats = beats_for(tl, lambda f: ("court", ["Dalton Trumbo"], []))
    stats = Assigner(tl, beats, pool, embed_texts, MatchConfig(max_photo_share=1.0)).run()
    assert stats.photos == 30 or stats.photos == len(tl.clips)


def test_photo_people_from_sidecar_and_file_name(tmp_path):
    a = tmp_path / "Hedda Hopper at a party (1950).jpg"
    a.write_bytes(b"x")
    b = tmp_path / "hearing_1947.jpg"
    b.write_bytes(b"x")
    (tmp_path / "hearing_1947.jpg.json").write_text(json.dumps({"persons": ["Dalton Trumbo"]}), encoding="utf-8")
    known = {"hedda hopper", "dalton trumbo", "bette davis"}
    assert photo_persons(a, known) == {"hedda hopper"}
    assert photo_persons(b, known) == {"dalton trumbo"}


def _write_photo(path, w=900, h=1200):
    img = np.full((h, w, 3), 90, np.uint8)
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (0, 0, 255), -1)
    path.write_bytes(cv2.imencode(".jpg", img)[1].tobytes())


def test_photos_are_indexed_as_one_still_shot(tmp_path):
    films = tmp_path / "films" / "05 - Kirk Douglas"
    films.mkdir(parents=True)
    _write_photo(films / "Spartacus premiere (1960).jpg")
    assert collect_sources([tmp_path / "films"], images=False) == []
    first = index_sources([tmp_path / "films"], tmp_path / "lib", progress=None)
    assert [r.status for r in first] == ["indexed"]
    with Library.open(tmp_path / "lib") as lib:
        src = lib.get_source(first[0].source_id)
        shots = lib.get_shots(src.id)
        assert (src.title, src.year, src.duration_ms, src.width, src.height) == ("Spartacus premiere", 1960, PHOTO_MS, 900, 1200)
        assert len(shots) == 1 and "photo" in shots[0].flags and shots[0].duration_ms == PHOTO_MS
        assert len(lib.get_keyframes(src.id)) == 1
    assert [r.status for r in index_sources([tmp_path / "films"], tmp_path / "lib", progress=None)] == ["cached"]


@pytest.mark.media
def test_photo_clip_is_frame_exact(tmp_path):
    src = tmp_path / "Ảnh (1947).jpg"
    _write_photo(src)
    settings = RenderSettings(Fraction(24000, 1001))
    out = tmp_path / "clip.mp4"
    result = run_tool(build_photo_command(str(src), 97, out, settings, zoom_in=False))
    assert result.returncode == 0, result.stderr
    check = verify_clip(out, 97, settings)
    assert check.ok, check.problems
