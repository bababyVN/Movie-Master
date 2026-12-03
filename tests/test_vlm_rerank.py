"""Tests for Phase B: Gemini vision client, contact-sheet visual reranker, hydration, and HTML badges."""
import io
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pytest

from movie_editor.match.assign import Assigner
from movie_editor.match.vlm_rerank import (
    RerankConfig,
    build_rerank_sheet,
    parse_rerank_answer,
    rerank_timeline,
    select_clips_for_rerank,
)
from movie_editor.modes import get_mode
from movie_editor.report.html_report import write_report
from movie_editor.script.llm_client import BudgetExceeded, ChatClient
from movie_editor.timeline import Timeline

from test_match import assert_no_overlap, beats_for, embed_texts, make_pool, timeline


def _make_thumb(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color).save(path, format="JPEG", quality=85)
    return path


def test_gemini_client_and_complete_vision(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    client = ChatClient("gemini", "gemini-2.5-flash", tmp_path / "cache", max_cost_usd=0.05)
    assert client.api_key == "test-google-key"

    img1 = _make_thumb(tmp_path / "a.jpg", (200, 40, 40))
    img2 = _make_thumb(tmp_path / "b.jpg", (40, 40, 200))
    seen_bodies = []

    class _Resp:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self._raw

    def fake_urlopen(req, timeout=0):
        seen_bodies.append(json.loads(req.data.decode("utf-8")))
        return _Resp({
            "choices": [{"message": {"content": '{"picks": [{"row": "R1", "choice": 2, "reason": "better"}]}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
        })

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        out1 = client.complete_vision("sys", "user prompt", [img1])
        out2 = client.complete_vision("sys", "user prompt", [img1])  # cache hit
        out3 = client.complete_vision("sys", "user prompt", [img2])  # cache miss (different image)

    assert "R1" in out1 and out1 == out2 and out3 == out1
    assert client.usage.calls == 2
    assert client.usage.cached == 1
    assert client.usage.cost_usd > 0.0
    content_parts = seen_bodies[0]["messages"][1]["content"]
    assert content_parts[0] == {"type": "text", "text": "user prompt"}
    assert content_parts[1]["type"] == "image_url"
    assert content_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    client.usage.cost_usd = client.max_cost_usd
    with pytest.raises(BudgetExceeded):
        client.complete_vision("sys", "new prompt", [img1])


def test_select_clips_for_rerank_scopes():
    pool = make_pool([(1, "stage", [], [], 7000, i) for i in range(60)])
    tl = timeline(1.0)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    assigner = Assigner(tl, beats, pool, embed_texts, config=get_mode("top15").match)
    assigner.run()

    # Force specific confidence/scores/chapters to test all 3 scopes cleanly
    for i, c in enumerate(tl.clips):
        c.chapter = "ch01"
        c.match_score = 0.85
        c.confidence = "ok"
        c.beat_id = 1 if i < 6 else 2
    tl.clips[2].confidence = "low"
    tl.clips[2].match_score = 0.25
    tl.clips[4].confidence = "spans_cut"

    all_sel = select_clips_for_rerank(assigner, RerankConfig(scope="all"))
    low_sel = select_clips_for_rerank(assigner, RerankConfig(scope="low"))
    smart_sel = select_clips_for_rerank(assigner, RerankConfig(scope="smart"))

    assert len(all_sel) == len(tl.clips)
    assert low_sel == [2]
    assert set(smart_sel) == {0, 2, 4, 6}  # opening + low + spans_cut + new beat opening


def test_rerank_mock_vlm_swaps_keeps_rejects_and_no_repeat(tmp_path):
    spec = [(1, "stage", [], [], 7000, i) for i in range(80)]
    pool = make_pool(spec, seed=5)
    for i, s in enumerate(pool.shots):
        s.shot_size = ["wide", "medium", "close-up"][i % 3]
    tl = timeline(0.8)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    assigner = Assigner(tl, beats, pool, embed_texts, config=get_mode("top15").match)
    assigner.run()

    thumb_a = _make_thumb(tmp_path / "thumbs" / "a.jpg", (180, 90, 40))

    def thumb_for_shot(shot_id: int, target_ms: int):
        return None if shot_id % 7 == 0 else thumb_a

    class FakeVLM:
        def __init__(self):
            self.sheets = []
            self.calls = 0

        def complete_vision(self, system, user, images):
            self.calls += 1
            self.sheets.extend(images)
            if self.calls == 1:
                return json.dumps({
                    "picks": [
                        {"row": "R1", "choice": 1, "reason": "already best framing"},
                        {"row": "R2", "choice": 3, "reason": "more dynamic action"},
                        {"row": "R3", "choice": 0, "reason": "no matching shot"},
                    ]
                })
            return "sorry, not valid json"

    fake = FakeVLM()
    old_r2_shot = tl.clips[1].shot_id
    stats = rerank_timeline(
        assigner,
        thumb_for_shot,
        mode="gemini",
        work_dir=tmp_path / "vlm",
        client=fake,
        config=RerankConfig(scope="all", batch_size=5, num_candidates=5),
        progress=lambda _: None,
    )

    assert stats.kept == 1
    assert stats.swapped == 1
    assert stats.rejected == 1
    assert stats.warnings  # second batch invalid JSON produced a clean warning
    assert fake.sheets and fake.sheets[0].exists()
    with Image.open(fake.sheets[0]) as im:
        assert im.format == "JPEG" and im.width > 500 and im.height > 300

    assert tl.clips[0].vlm_status == "kept"
    assert tl.clips[1].vlm_status == "swapped" and tl.clips[1].shot_id != old_r2_shot
    assert tl.clips[2].vlm_status == "rejected" and tl.clips[2].confidence == "low"

    # Strict no-repeat & no overlap after swaps, and alternatives never use taken shots
    used = [c.shot_id for c in tl.clips if c.status == "assigned"]
    assert len(used) == len(set(used))
    assert_no_overlap(tl)
    used_set = set(used)
    assert all(a["shot_id"] not in used_set for a in tl.clips[1].alternatives)


def test_rerank_manual_two_pass_and_hydrate_roundtrip(tmp_path):
    spec = [(1, "stage", [], [], 7000, i) for i in range(60)]
    pool = make_pool(spec, seed=9)
    tl = timeline(0.5)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    cfg = get_mode("top15").match
    Assigner(tl, beats, pool, embed_texts, config=cfg).run()
    tl.save(tmp_path)

    # Reload timeline from disk and hydrate a fresh Assigner (standalone `rerank` path)
    tl_loaded = Timeline.load(tmp_path)
    hydrated = Assigner(tl_loaded, beats, pool, embed_texts, config=cfg)
    hydrated.hydrate_from_timeline()
    thumb = _make_thumb(tmp_path / "t.jpg", (50, 160, 80))

    vlm_dir = tmp_path / "vlm"
    s1 = rerank_timeline(hydrated, lambda *_: thumb, "manual", vlm_dir,
                         config=RerankConfig(scope="all", batch_size=20, num_candidates=4))
    assert len(s1.pending_sheets) == 1
    assert (vlm_dir / "sheet_001.jpg").is_file()
    assert (vlm_dir / "prompt_001.txt").is_file()
    assert (vlm_dir / "meta_001.json").is_file()

    # Fill answer_001.json and run pass 2 on a freshly hydrated Assigner
    meta = json.loads((vlm_dir / "meta_001.json").read_text(encoding="utf-8"))
    target_shot_idx = meta[0]["options"][1]["shot_index"]
    expected_shot_id = pool.shots[target_shot_idx].shot_id
    (vlm_dir / "answer_001.json").write_text(
        json.dumps({"picks": [{"row": "R1", "choice": 2, "reason": "matches <script> safely"}]}),
        encoding="utf-8",
    )

    tl_pass2 = Timeline.load(tmp_path)
    hydrated2 = Assigner(tl_pass2, beats, pool, embed_texts, config=cfg)
    hydrated2.hydrate_from_timeline()
    s2 = rerank_timeline(hydrated2, lambda *_: thumb, "manual", vlm_dir,
                         config=RerankConfig(scope="all", batch_size=20, num_candidates=4))
    assert not s2.pending_sheets
    assert s2.swapped == 1
    assert tl_pass2.clips[0].shot_id == expected_shot_id
    assert tl_pass2.clips[0].vlm_status == "swapped"

    report = write_report(tl_pass2, beats, tmp_path, lambda _: thumb)
    html_text = report.read_text(encoding="utf-8")
    assert "AI Director (swapped)" in html_text
    assert "&lt;script&gt;" in html_text
    assert "<script>" not in html_text


def test_parse_rerank_answer_handles_fences():
    raw = "```json\n{\"picks\": [{\"row\": \"r1\", \"choice\": 4, \"reason\": \"clear action\"}]}\n```"
    parsed = parse_rerank_answer(raw)
    assert parsed == {"R1": (4, "clear action")}


def test_manual_meta_survives_pool_reindexing(tmp_path):
    """Adding new sources between manual sheet generation and applying answers must still resolve the right clip."""
    import numpy as np
    from movie_editor.match.assign import Assigner, FootagePool, MatchConfig, PoolShot
    from movie_editor.match.vlm_rerank import RerankConfig, rerank_timeline
    from movie_editor.script.visual_plan import Beat
    from movie_editor.timebase import Fraction
    from movie_editor.timeline import Timeline, TimelineClip

    def embed_texts(texts):
        return np.array([[1.0, 0.0, 0.0]] * len(texts), dtype=np.float32)

    s_a = PoolShot(1, 1, str(tmp_path / "A.mp4"), "Film A", 0, 4000, scene_group=1,
                   kf_rows=[0], kf_times=[1000], phashes=[0b1010101010101010], shot_size="medium")
    s_b = PoolShot(2, 2, str(tmp_path / "B.mp4"), "Film B", 0, 4000, scene_group=2,
                   kf_rows=[1], kf_times=[1000], phashes=[0b0101010101010101], shot_size="wide")
    s_c = PoolShot(3, 3, str(tmp_path / "C.mp4"), "Film C", 0, 4000, scene_group=3,
                   kf_rows=[2], kf_times=[1000], phashes=[0b1111000011110000], shot_size="close-up")
    embs = np.array([[1.0, 0.0, 0.0], [0.85, 0.52, 0.0], [0.1, 0.99, 0.0]], dtype=np.float32)
    pool1 = FootagePool([s_a, s_b, s_c], embs)
    beats = [Beat(1, "ch01", 0, 2000, 1, 1, "Hero enters room.", queries=["hero enters"], visual_focus="scene")]
    tl = Timeline(fps=Fraction(24, 1), width=1920, height=1080, total_frames=48, clips=[
        TimelineClip(1, "0001_ch01.mp4", "ch01", 0, 48, 1, 1, "Hero enters room.", beat_id=1)
    ])
    cfg = MatchConfig(w_rel=1.0, w_person=0.0, w_film=0.0, w_quality=0.0, margin_ms=100)
    a1 = Assigner(tl, beats, pool1, embed_texts, config=cfg)
    a1.run()
    tl.save(tmp_path)

    thumb = _make_thumb(tmp_path / "t.jpg", (50, 160, 80))
    vlm_dir = tmp_path / "vlm"
    rerank_timeline(a1, lambda *_: thumb, "manual", vlm_dir,
                    config=RerankConfig(scope="all", batch_size=5, num_candidates=4))
    meta = json.loads((vlm_dir / "meta_001.json").read_text(encoding="utf-8"))
    target_opt = next(o for o in meta[0]["options"] if o["source_path"].endswith("B.mp4"))
    (vlm_dir / "answer_001.json").write_text(
        json.dumps({"picks": [{"row": "R1", "choice": target_opt["option_num"], "reason": "pick Film B"}]}),
        encoding="utf-8",
    )

    # Shift pool indices by inserting a new Film X at the front and changing shot_ids!
    s_x = PoolShot(99, 0, str(tmp_path / "X.mp4"), "Film X", 0, 4000, scene_group=9,
                   kf_rows=[0], kf_times=[1000], phashes=[0b1100110011001100], shot_size="close-up")
    s_a2 = PoolShot(10, 1, str(tmp_path / "A.mp4"), "Film A", 0, 4000, scene_group=1,
                    kf_rows=[1], kf_times=[1000], phashes=[0b1010101010101010], shot_size="medium")
    s_b2 = PoolShot(20, 2, str(tmp_path / "B.mp4"), "Film B", 0, 4000, scene_group=2,
                    kf_rows=[2], kf_times=[1000], phashes=[0b0101010101010101], shot_size="wide")
    s_c2 = PoolShot(30, 3, str(tmp_path / "C.mp4"), "Film C", 0, 4000, scene_group=3,
                    kf_rows=[3], kf_times=[1000], phashes=[0b1111000011110000], shot_size="close-up")
    embs2 = np.array([[0.2, 0.9, 0.0], [1.0, 0.0, 0.0], [0.85, 0.52, 0.0], [0.1, 0.99, 0.0]], dtype=np.float32)
    pool2 = FootagePool([s_x, s_a2, s_b2, s_c2], embs2)

    tl2 = Timeline.load(tmp_path)
    a2 = Assigner(tl2, beats, pool2, embed_texts, config=cfg)
    a2.hydrate_from_timeline()
    stats2 = rerank_timeline(a2, lambda *_: thumb, "manual", vlm_dir,
                             config=RerankConfig(scope="all", batch_size=5, num_candidates=4))
    assert stats2.swapped == 1
    assert tl2.clips[0].source_path.endswith("B.mp4")
    assert tl2.clips[0].shot_id == 20
