"""M2 indexing tests on synthetic films with known hard cuts (needs ffmpeg on PATH)."""
from fractions import Fraction
import shutil
import sqlite3
import subprocess

import pytest

from movie_editor.indexing import pipeline
from movie_editor.indexing.analyze import analyze_film
from movie_editor.indexing.decode import FrameReader
from movie_editor.indexing.keyframes import keyframe_targets
from movie_editor.library import Library, fingerprint_file

pytestmark = [pytest.mark.media, pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")]

SIZE = "320x240"


def _film(path, segments, vfr=False):
    """segments: list of (lavfi source without size/rate, rate, frames, extra filter or '')."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    chains = []
    for i, (src, rate, frames, vf) in enumerate(segments):
        dur = Fraction(frames) / Fraction(rate)
        cmd += ["-f", "lavfi", "-i", f"{src}{':' if '=' in src else '='}size={SIZE}:rate={rate}:duration={float(dur):.6f}"]
        chains.append(f"[{i}:v]{vf + ',' if vf else ''}trim=end_frame={frames},setsar=1,format=yuv420p[s{i}]")
    graph = ";".join(chains) + ";" + "".join(f"[s{i}]" for i in range(len(segments))) + \
        f"concat=n={len(segments)}:v=1:a=0[v]"
    cmd += ["-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast",
            "-video_track_timescale", "90000"]
    if vfr:
        cmd += ["-fps_mode", "vfr"]
    else:
        cmd += ["-r", str(segments[0][1])]
    subprocess.run(cmd + [str(path)], check=True)
    truth, t = [], Fraction(0)
    for _, rate, frames, _ in segments[:-1]:
        t += Fraction(frames) / Fraction(rate)
        truth.append(float(t) * 1000)
    return path, truth


def _segments(rate):
    r = Fraction(rate)
    n = lambda s: int(round(s * r))  # noqa: E731
    return [
        ("testsrc2", rate, n(2.0), ""),
        ("smptebars", rate, n(1.6), ""),
        ("color=c=black", rate, n(1.2), ""),
        ("testsrc2", rate, n(1.5), "hflip"),
        ("testsrc", rate, n(1.2), "negate"),
        ("color=c=red", rate, n(1.0), ""),
        ("rgbtestsrc", rate, n(1.4), ""),
    ]


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    d = tmp_path_factory.mktemp("idx")
    vfr = [("testsrc2", 24, 48, ""), ("smptebars", 30, 45, ""), ("color=c=black", 15, 18, ""),
           ("rgbtestsrc", 50, 75, ""), ("testsrc2", 12, 18, "vflip")]
    return {
        "cfr25": _film(d / "Synthetic Film (1999).mp4", _segments(25)),
        "ntsc": _film(d / "ntsc_29.97.mp4", _segments("30000/1001")),
        "vfr": _film(d / "vfr.mp4", vfr, vfr=True),
    }


def _check_cuts(analysis, truth, tol_ms):
    starts = [s.start_ms for s in analysis.shots[1:]]
    assert len(starts) == len(truth), (starts, truth)
    for got, want in zip(starts, truth):
        assert abs(got - want) <= tol_ms, (starts, truth)


@pytest.mark.parametrize("name,tol", [("cfr25", 41), ("ntsc", 34), ("vfr", 50)])
def test_cut_accuracy(films, tmp_path, name, tol):
    path, truth = films[name]
    a = analyze_film(path, tmp_path / "thumbs", "thumbs")
    _check_cuts(a, truth, tol)
    assert a.shots[0].start_ms == 0
    for prev, nxt in zip(a.shots, a.shots[1:]):
        assert prev.end_ms == nxt.start_ms
    black = [s for s in a.shots if "black" in s.flags]
    assert len(black) == 1
    for k in a.keyframes:
        shot = a.shots[k.shot_idx]
        assert shot.start_ms <= k.t_ms < shot.end_ms
        assert (tmp_path / k.thumb_path).is_file()


def test_vfr_timestamps_are_real_pts(films):
    path, truth = films["vfr"]
    times = [t for t, _ in FrameReader(path, 96)]
    assert len(times) == 48 + 45 + 18 + 75 + 18
    assert times[47] == pytest.approx(47 * 1000 / 24, abs=1)
    assert times[48] == pytest.approx(truth[0], abs=1)
    assert times[48 + 45] == pytest.approx(truth[1], abs=1)


def test_fade_to_black_creates_boundary(tmp_path):
    path, _ = _film(tmp_path / "fade.mp4", [("testsrc2", 25, 50, "fade=t=out:st=1.4:d=0.6"),
                                             ("color=c=black", 25, 25, ""),
                                             ("smptebars", 25, 50, "fade=t=in:st=0:d=0.6")])
    a = analyze_film(path, tmp_path / "t", "t")
    black = [s for s in a.shots if "black" in s.flags]
    assert len(black) == 1
    assert 1700 <= black[0].start_ms <= 2040 and 2960 <= black[0].end_ms <= 3400


def test_keyframe_targets():
    assert keyframe_targets(0, 800) == [400]
    assert keyframe_targets(0, 5000) == [1000, 2500, 4000]
    assert len(keyframe_targets(0, 20000)) == 5


def test_fingerprint(tmp_path):
    a = tmp_path / "a.bin"
    a.write_bytes(bytes(range(256)) * 50000)
    b = tmp_path / "renamed.bin"
    shutil.copy(a, b)
    assert fingerprint_file(a) == fingerprint_file(b)
    data = bytearray(a.read_bytes())
    data[0] ^= 1
    b.write_bytes(bytes(data))
    assert fingerprint_file(a) != fingerprint_file(b)


def test_schema_from_empty(tmp_path):
    with Library.open(tmp_path / "lib") as lib:
        from movie_editor.library.db import SCHEMA_VERSION
        assert lib.schema_version() == SCHEMA_VERSION
        names = {r[0] for r in lib.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"meta", "sources", "shots", "keyframes", "faces", "face_clusters", "persons"} <= names
        assert lib.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with Library.open(tmp_path / "lib") as lib:  # re-open is a no-op
        assert lib.schema_version() == SCHEMA_VERSION
    conn = sqlite3.connect(tmp_path / "lib" / "library.sqlite")
    assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == str(SCHEMA_VERSION)
    conn.close()


def test_title_year():
    from movie_editor.library import parse_title_year
    assert parse_title_year("She Done Him Wrong (1933).mp4") == ("She Done Him Wrong", 1933)
    assert parse_title_year("some_movie.name.mkv") == ("some movie name", None)
    assert parse_title_year("Casablanca.1942.[1080p].mkv") == ("Casablanca.1942.[1080p]".replace(".", " "), None)


def test_index_cache_rename_and_atomicity(films, tmp_path, monkeypatch):
    path, truth = films["cfr25"]
    lib_dir = tmp_path / "lib"
    res = pipeline.index_sources([path], lib_dir, workers=1, progress=None)
    assert [r.status for r in res] == ["indexed"]
    r = res[0]
    assert r.title == "Synthetic Film" and r.shots == len(truth) + 1 and r.keyframes > r.shots
    assert r.usable_shots < r.shots  # black shot is unusable
    with Library.open(lib_dir) as lib:
        src = lib.list_sources()[0]
        assert src.year == 1999 and src.fps == "25/1" and src.stages["shots"] == pipeline.stage_version()
        shots = lib.get_shots(src.id)
        for k in lib.get_keyframes(src.id):
            assert lib.abspath(k.thumb_path).is_file()
        assert not (lib.source_dir(src.id) / "thumbs.tmp").exists()
        assert any("black" in s.flags for s in shots)

    # re-run: cache hit
    assert [r.status for r in pipeline.index_sources([path], lib_dir, workers=1, progress=None)] == ["cached"]
    # renamed copy: same fingerprint -> cache hit, stored path updated
    copy = tmp_path / "other name.mp4"
    shutil.copy(path, copy)
    res = pipeline.index_sources([copy], lib_dir, workers=1, progress=None)
    assert [r.status for r in res] == ["cached"]
    with Library.open(lib_dir) as lib:
        assert len(lib.list_sources()) == 1
        assert lib.list_sources()[0].path == str(copy.resolve())

    # forced re-index that crashes mid-film leaves no half state, next run redoes it
    def boom(path, tmp_dir, *a, **k):
        from pathlib import Path
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        (Path(tmp_dir) / "partial.jpg").write_bytes(b"x")
        raise RuntimeError("killed")
    monkeypatch.setattr(pipeline, "_worker", boom)
    res = pipeline.index_sources([copy], lib_dir, workers=1, progress=None, force=True)
    assert res[0].status == "failed"
    with Library.open(lib_dir) as lib:
        assert "shots" not in lib.list_sources()[0].stages
    monkeypatch.undo()
    res = pipeline.index_sources([copy], lib_dir, workers=1, progress=None)
    assert res[0].status == "indexed" and res[0].shots == len(truth) + 1
    with Library.open(lib_dir) as lib:
        src = lib.list_sources()[0]
        assert not (lib.source_dir(src.id) / "thumbs.tmp").exists()
        assert lib.conn.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == len(truth) + 1


def test_parallel_workers(films, tmp_path):
    res = pipeline.index_sources([films["ntsc"][0], films["vfr"][0]], tmp_path / "lib", workers=2, progress=None)
    assert [r.status for r in res] == ["indexed", "indexed"]
    assert res[0].shots == len(films["ntsc"][1]) + 1 and res[1].shots == len(films["vfr"][1]) + 1
