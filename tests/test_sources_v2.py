"""Tests for Phase D: source intent -> matcher bridge, anti-remake/faux filters, LoC fallback, cached stock, --from-plan, Web UI /api/sources."""
from fractions import Fraction
import json
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from movie_editor.library import Library
from movie_editor.library.db import KeyframeRecord, ShotRecord
from movie_editor.match.assign import Assigner, FootagePool, PoolShot
from movie_editor.modes import get_mode
from movie_editor.script.visual_plan import Beat, save_plan
from movie_editor.sources.fetch import (
    FetchError,
    FetchSettings,
    Found,
    collect_sources_for,
    pick_archive_file,
    pick_youtube_trailer,
    take_stock,
)
from movie_editor.sources.research import FilmNeed, needs_from_visual_plan
from movie_editor.stages import build_pool
from movie_editor.timeline import Timeline, TimelineClip
from movie_editor.ui.server import UIState, _build_job_args, create_server

from test_match import CONCEPTS, DIM, beats_for, embed_texts, make_pool, timeline

FPS = Fraction(24)


def test_video_sidecar_intent_and_archival_newsreel_priority(tmp_path):
    lib_dir = tmp_path / "lib"
    films_dir = tmp_path / "films"
    films_dir.mkdir()
    vid_fictional = films_dir / "Paths of Glory (1957).mp4"
    vid_newsreel = films_dir / "Newsreel - Hollywood Red Probe (1947).mp4"
    vid_fictional.write_bytes(b"a")
    vid_newsreel.write_bytes(b"b")
    Path(str(vid_newsreel) + ".json").write_text(json.dumps({
        "kind": "newsreel",
        "persons": ["Kirk Douglas"],
        "searched_for": "HUAC Hollywood Ten hearing",
        "target_beats": [2],
    }), encoding="utf-8")

    with Library.open(lib_dir) as lib:
        rng = np.random.default_rng(42)
        s1, _ = lib.get_or_create_source(vid_fictional, "fp1", duration_ms=1_000_000, fps="24", width=384, height=216)
        s2, _ = lib.get_or_create_source(vid_newsreel, "fp2", duration_ms=1_000_000, fps="24", width=384, height=216)
        for sid, concept in ((s1.id, "stage"), (s2.id, "office")):
            shots = [ShotRecord(i, i * 150_000, i * 150_000 + 7000, set(), 0.9, 3.0, i) for i in range(6)]
            kfs = [KeyframeRecord(i, i * 150_000 + 3500, f"sources/{sid}/k{i}.jpg") for i in range(6)]
            lib.replace_shots_and_keyframes(sid, shots, kfs, "shots", "1")
            vecs = []
            for _ in range(6):
                v = CONCEPTS[concept] + rng.normal(scale=0.12, size=DIM)
                vecs.append(v / np.linalg.norm(v))
            embs = np.stack(vecs).astype(np.float32)
            emb_path = lib.source_dir(sid) / "embeddings.npy"
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(emb_path, embs.astype(np.float16))
            lib.set_keyframe_emb_rows({k.id: idx for idx, k in enumerate(lib.get_keyframes(sid))})
        pool, _ = build_pool(lib, [s1.id, s2.id])

    nr_shots = [s for s in pool.shots if s.source_id == s2.id]
    assert nr_shots[0].source_kind == "newsreel"
    assert 2 in nr_shots[0].target_beats
    assert "huac" in nr_shots[0].intent_tags
    assert "kirk douglas" in nr_shots[0].cast_hints
    assert nr_shots[0].persons == frozenset()  # video sidecar must NOT fake confirmed YuNet face cluster

    tl = timeline(0.25)
    beats = [
        Beat(1, "ch05", 0, 7500, 1, 2, "Opening scene", ["Kirk Douglas"], [], ["stage"], archival=False),
        Beat(2, "ch05", 7500, 20000, 3, 5, "In 1947 HUAC held a Hollywood hearing.", ["Kirk Douglas"], [], ["stage"], archival=True),
    ]
    Assigner(tl, beats, pool, embed_texts, config=get_mode("top15").match).run()
    beat2_clips = [c for c in tl.clips if c.beat_id == 2]
    assert beat2_clips and all(c.film == "Newsreel - Hollywood Red Probe (1947)" for c in beat2_clips)


def test_youtube_anti_remake_and_faux_filter():
    # Mary Pickford 1917 film must reject untagged Shirley Temple 1938 remake
    entries = [
        {"id": "remake", "title": "Shirley Temple Rebecca Of Sunnybrook Farm Movie Trailer", "duration": 120, "view_count": 900000},
        {"id": "faux", "title": "Rebecca of Sunnybrook Farm (1917) Faux Trailer", "duration": 120, "view_count": 900000},
        {"id": "real", "title": "Rebecca of Sunnybrook Farm - Mary Pickford Trailer", "duration": 130, "view_count": 500},
    ]
    film = FilmNeed("Rebecca of Sunnybrook Farm", 1917, ["Mary Pickford"])
    assert pick_youtube_trailer(entries[:2], film, star="Mary Pickford") is None
    assert pick_youtube_trailer(entries, film, star="Mary Pickford")["id"] == "real"


def test_loc_fallback_on_wikimedia_429(tmp_path):
    class LocFallbackHttp:
        def __init__(self):
            self.downloads = []

        def json(self, url, params=None):
            if "commons" in url:
                raise FetchError("HTTP 429: Too Many Requests")
            if "loc.gov" in url:
                return {"results": [{
                    "title": "Rita Hayworth studio portrait 1945",
                    "created_published_date": "1945",
                    "image": {"full": "//tile.loc.gov/rita_1945.jpg"},
                    "links": {"item": "https://www.loc.gov/item/12345/"},
                }]}
            return {"response": {"docs": []}}

        def download(self, url, dest, max_bytes, progress=None):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"img")
            self.downloads.append(url)
            return 3

    from movie_editor.sources.research import ChapterNeeds
    root = tmp_path / "films"
    needs = [ChapterNeeds("ch12", "12. Rita Hayworth", 12, 60_000, star="Rita Hayworth",
                          people=["Rita Hayworth"], photo_queries=["Rita Hayworth"], folder="12 - Rita Hayworth")]
    http = LocFallbackHttp()
    res = collect_sources_for(needs, root, {}, FetchSettings(download=True), http, progress=lambda _: None)
    assert len(res["ch12"]) == 1
    assert "loc.gov" in res["ch12"][0].page_url
    assert res["ch12"][0].file.endswith(".jpg")
    assert http.downloads == ["https://tile.loc.gov/rita_1945.jpg"]


def test_archive_pick_finds_srt_and_cached_take_stock(tmp_path):
    class MetaHttp:
        def json(self, url, params=None):
            return {"files": [
                {"name": "film.mp4", "format": "h.264", "source": "original", "size": "5000", "height": "720", "length": "3600"},
                {"name": "film.en.srt", "format": "SubRip", "size": "1200"},
            ]}

    f = Found("film", "The Stranger (1946)", "The Stranger", "https://archive.org/details/x", "PD", "ok", 1946, "x")
    assert pick_archive_file(MetaHttp(), f, 100_000)
    assert f.subtitle_url.endswith("film.en.srt")

    # Cached take_stock reads duration from library.sqlite
    lib_dir = tmp_path / "lib"
    films_dir = tmp_path / "films" / "09 - Orson Welles"
    films_dir.mkdir(parents=True)
    mov = films_dir / "The Stranger (1946).mp4"
    mov.write_bytes(b"dummy")
    with Library.open(lib_dir) as lib:
        lib.get_or_create_source(mov, "fp_stranger", duration_ms=5400_000, fps="24", width=640, height=480)
    stock = take_stock(tmp_path / "films", library_dir=lib_dir)
    assert stock["09 - Orson Welles"].video_ms == 5400_000


def test_needs_from_visual_plan_and_ui_sources_api(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    beats = [
        Beat(1, "ch12", 0, 4000, 1, 2, "Rita Hayworth in Gilda.", ["Rita Hayworth"], ["Gilda (1946)"], ["glamorous woman"], archival=False),
        Beat(2, "ch12", 4000, 9000, 3, 4, "In 1956 federal court ruled against her.", ["Rita Hayworth"], [], ["courtroom"], archival=True,
             mentioned_missing_films=["Affair in Trinidad (1952)"]),
    ]
    save_plan(beats, proj / "visual_plan.json")
    tl = Timeline(FPS, 1920, 1080, 216, [
        TimelineClip(1, "0001_ch12.mp4", "ch12", 0, 96, "Rita", status="assigned", match_score=0.85, confidence="ok", beat_id=1),
        TimelineClip(2, "0002_ch12.mp4", "ch12", 96, 216, "Court", status="assigned", match_score=0.18, confidence="low", beat_id=2),
    ])
    tl.save(proj)

    ch_needs, beat_needs = needs_from_visual_plan(proj)
    assert len(ch_needs) == 1 and ch_needs[0].star == "Rita Hayworth"
    assert any(f.label == "Affair in Trinidad (1952)" for f in ch_needs[0].films)
    assert len(ch_needs[0].events) == 1
    assert [b.beat_id for b in beat_needs] == [2]

    # Test _build_job_args & GET /api/sources
    action, argv = _build_job_args({
        "action": "sources",
        "from_plan": str(proj),
        "movies": str(tmp_path / "films"),
        "out": str(proj),
        "fetch": True,
        "youtube_trailers": True,
        "fill_gaps": True,
    }, tmp_path / "lib")
    assert action == "sources"
    assert "--from-plan" in argv and "--fill-gaps" in argv and "--youtube-trailers" in argv

    (proj / "sources_plan.json").write_text(json.dumps([{"label": "ch12", "star": "Rita Hayworth", "films": []}]), encoding="utf-8")
    (proj / "sources_found.json").write_text(json.dumps({"ch12": []}), encoding="utf-8")
    state = UIState(default_library=tmp_path / "lib", initial_project=proj)
    server = create_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sources?" + urllib.parse.urlencode({"out": str(proj)})) as r:
            data = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and data["has_plan"] and data["plan"][0]["star"] == "Rita Hayworth"
    finally:
        server.shutdown()
        server.server_close()


def test_doc_external_mode_and_archival_photo_preference(tmp_path):
    m = get_mode("doc_external")
    assert m.match.prefer_archival_media is True
    assert m.match.max_photo_share == pytest.approx(0.15)

    lib_dir = tmp_path / "lib"
    films_dir = tmp_path / "films"
    photos_dir = films_dir / "photos"
    photos_dir.mkdir(parents=True)
    vid_fictional = films_dir / "The Red House (1947).mp4"
    vid_stock = films_dir / "Prelinger - Prison Reformatory (1950).mp4"
    img_photo = photos_dir / "Rory Calhoun Confidential 1955.jpg"
    vid_fictional.write_bytes(b"a")
    vid_stock.write_bytes(b"b")
    img_photo.write_bytes(b"c")
    Path(str(vid_stock) + ".json").write_text(json.dumps({
        "kind": "stock",
        "searched_for": "prison bars federal reformatory",
    }), encoding="utf-8")
    Path(str(img_photo) + ".json").write_text(json.dumps({
        "kind": "photo",
        "persons": ["Rory Calhoun"],
        "searched_for": "Confidential magazine cover",
    }), encoding="utf-8")

    with Library.open(lib_dir) as lib:
        rng = np.random.default_rng(7)
        s1, _ = lib.get_or_create_source(vid_fictional, "fp1", duration_ms=1_000_000, fps="24", width=384, height=216)
        s2, _ = lib.get_or_create_source(vid_stock, "fp2", duration_ms=1_000_000, fps="24", width=384, height=216)
        s3, _ = lib.get_or_create_source(img_photo, "fp3", duration_ms=10_000, fps="24", width=800, height=600)
        for sid, concept, is_img in ((s1.id, "stage", False), (s2.id, "office", False), (s3.id, "crowd", True)):
            n_shots = 1 if is_img else 4
            shots = [ShotRecord(i, i * 150_000, i * 150_000 + 8000, {"photo"} if is_img else set(), 0.9, 3.0, i)
                     for i in range(n_shots)]
            kfs = [KeyframeRecord(i, i * 150_000 + 3500, f"sources/{sid}/k{i}.jpg") for i in range(n_shots)]
            lib.replace_shots_and_keyframes(sid, shots, kfs, "shots", "1")
            vecs = []
            for _ in range(n_shots):
                v = CONCEPTS[concept] + rng.normal(scale=0.12, size=DIM)
                vecs.append(v / np.linalg.norm(v))
            embs = np.stack(vecs).astype(np.float32)
            emb_path = lib.source_dir(sid) / "embeddings.npy"
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(emb_path, embs.astype(np.float16))
            lib.set_keyframe_emb_rows({k.id: idx for idx, k in enumerate(lib.get_keyframes(sid))})
        pool, _ = build_pool(lib, [s1.id, s2.id, s3.id])

    beats = [
        Beat(1, "ch00", 0, 3000, 1, 1, "Confidential magazine cover story.", ["Rory Calhoun"], [], ["crowd"], archival=True),
        Beat(2, "ch00", 3000, 6000, 2, 2, "Federal prison reformatory behind bars.", [], [], ["office"], archival=True),
        Beat(3, "ch00", 6000, 9000, 3, 3, "Stage lights in theater.", [], ["The Red House (1947)"], ["stage"], archival=False),
        Beat(4, "ch00", 9000, 12000, 4, 4, "Inside courtroom hall.", [], ["The Red House (1947)"], ["stage"], archival=False),
        Beat(5, "ch00", 12000, 15000, 5, 5, "Crowd outside theater.", [], ["The Red House (1947)"], ["stage"], archival=False),
        Beat(6, "ch00", 15000, 18000, 6, 6, "Street scene.", [], ["The Red House (1947)"], ["stage"], archival=False),
        Beat(7, "ch00", 18000, 21000, 7, 7, "Backstage hallway.", [], ["The Red House (1947)"], ["stage"], archival=False),
    ]
    tl = Timeline(FPS, 1920, 1080, 504, [
        TimelineClip(1, "0001_ch00.mp4", "ch00", 0, 72, "Confidential cover", beat_id=1),
        TimelineClip(2, "0002_ch00.mp4", "ch00", 72, 144, "Federal prison", beat_id=2),
        TimelineClip(3, "0003_ch00.mp4", "ch00", 144, 216, "Stage lights", beat_id=3),
        TimelineClip(4, "0004_ch00.mp4", "ch00", 216, 288, "Courtroom hall", beat_id=4),
        TimelineClip(5, "0005_ch00.mp4", "ch00", 288, 360, "Theater crowd", beat_id=5),
        TimelineClip(6, "0006_ch00.mp4", "ch00", 360, 432, "Street scene", beat_id=6),
        TimelineClip(7, "0007_ch00.mp4", "ch00", 432, 504, "Backstage hallway", beat_id=7),
    ])
    Assigner(tl, beats, pool, embed_texts, config=m.match).run()
    assert Path(tl.clips[0].source_path).name == "Rory Calhoun Confidential 1955.jpg"
    assert Path(tl.clips[1].source_path).name == "Prelinger - Prison Reformatory (1950).mp4"


def test_newsreel_stopword_filter_and_prelinger_ia_photo_fetch():
    from movie_editor.sources.fetch import search_newsreels, search_prelinger_broll, search_ia_photos
    from movie_editor.sources.research import EventNeed

    class ArchiveMockHttp:
        def json(self, url, params=None):
            q = (params or {}).get("q", "")
            if "universal_newsreels" in q:
                # Simulate unrelated Hungarian UN newsreel that matched only stopwords
                return {"response": {"docs": [
                    {"identifier": "un_1956", "title": "Walk Out Hungarian puppets Quit UN Assembly",
                     "description": "United Nations delegate", "year": 1956, "downloads": 100},
                ]}}
            if "prelinger" in q:
                return {"response": {"docs": [
                    {"identifier": "prelinger_forest", "title": "Lumberjack Forestry Operations 1948",
                     "year": 1948, "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/", "downloads": 50},
                ]}}
            if "mediatype:image" in q:
                return {"response": {"docs": [
                    {"identifier": "ia_rock_1954", "title": "Rock Hudson Portrait 1954",
                     "description": "Actor Rock Hudson", "year": 1954,
                     "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/", "downloads": 20},
                ]}}
            return {"response": {"docs": []}}

    http = ArchiveMockHttp()
    # Must NOT return the unrelated UN Hungary newsreel
    ev = EventNeed("Confidential magazine expose on Rock Hudson", 1956, newsreel_query="So how did a scandal")
    assert search_newsreels(http, ev, limit=2, people=["Rock Hudson"]) == []

    # Prelinger archival B-roll search returns kind="stock"
    stocks = search_prelinger_broll(http, "lumberjack forest woods", "lumberjack", limit=2, target_beats=[9])
    assert len(stocks) == 1
    assert stocks[0].kind == "stock" and stocks[0].target_beats == [9]

    # Archive.org historical image fallback
    imgs = search_ia_photos(http, "Rock Hudson", ["Rock Hudson"], limit=3, latest_year=1965)
    assert len(imgs) == 1
    assert imgs[0].persons == ["Rock Hudson"] and "archive.org/services/img/ia_rock_1954" in imgs[0].download_url

