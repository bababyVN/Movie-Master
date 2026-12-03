"""Tests for Phase C: CliVisionClient, mux_voice, and Local Web UI HTTP API."""
from fractions import Fraction
import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from movie_editor.match.vlm_rerank import CliVisionClient
from movie_editor.media import ffprobe_json
from movie_editor.render import mux_voice
from movie_editor.timeline import Timeline, TimelineClip
from movie_editor.ui.server import UIState, create_server

FPS = Fraction(24)


def test_cli_vision_client_presets_custom_cache_and_error(tmp_path):
    img = tmp_path / "sheet_001.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-data")

    calls = []

    def fake_run(argv, input=None, **kwargs):
        calls.append((argv, input))
        return SimpleNamespace(returncode=0, stdout='{"picks":[{"row":"R1","choice":2,"reason":"ok"}]}', stderr="")

    cli = CliVisionClient("codex", tmp_path / "cache")
    with patch("subprocess.run", side_effect=fake_run):
        out1 = cli.complete_vision("sys", "user", [img])
        out2 = cli.complete_vision("sys", "user", [img])  # disk cache hit

    assert out1 == out2 and '"choice":2' in out1
    assert cli.usage.calls == 1 and cli.usage.cached == 1
    assert calls[0][0] == ["codex", "exec", "-i", str(img), "-"]
    assert "user" in calls[0][1]

    # Custom template with {image} and {prompt}
    custom = CliVisionClient('my-agent --img "{image}" --p "{prompt}"', tmp_path / "cache2")
    with patch("subprocess.run", side_effect=fake_run):
        custom.complete_vision("sys", "user", [img])
    argv_custom = calls[-1][0]
    assert argv_custom[0] == "my-agent" and argv_custom[2] == str(img) and argv_custom[4].endswith(".txt")

    # Non-zero exit raises RuntimeError
    bad = CliVisionClient("claude", tmp_path / "cache3")
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="auth missing")):
        with pytest.raises(RuntimeError, match="CLI VLM failed"):
            bad.complete_vision("sys", "user", [img])


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
def test_mux_voice_produces_video_and_audio(tmp_path):
    vid = tmp_path / "video.mp4"
    wav = tmp_path / "voice.wav"
    out = tmp_path / "master_with_voice.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=2",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        str(wav),
    ], check=True)

    res = mux_voice(vid, wav, out)
    assert res == out and out.is_file()
    info = ffprobe_json(out, "-show_entries", "stream=codec_type,codec_name")
    types = sorted(s["codec_type"] for s in info["streams"])
    assert types == ["audio", "video"]


def _http_json(url: str, method: str = "GET", payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_web_ui_api_swap_lock_and_range_security(tmp_path):
    lib_dir = tmp_path / "AME_library"
    lib_dir.mkdir()
    proj = tmp_path / "proj1"
    proj.mkdir()
    (proj / "clips").mkdir()
    sample_mp4 = proj / "clips" / "0001_ch01.mp4"
    sample_mp4.write_bytes(b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    outside = tmp_path.parent / "secret_outside_test.txt"
    outside_created = False
    if not outside.exists():
        outside.write_text("secret", encoding="utf-8")
        outside_created = True

    tl = Timeline(
        FPS, 1920, 1080, 144,
        [
            TimelineClip(
                1, "0001_ch01.mp4", "ch01", 0, 72, "Opening line",
                source_path="film.mp4", source_start_ms=1000, status="assigned", render_status="ok",
                film="Film A", shot_id=10, match_score=0.7, confidence="ok",
                alternatives=[
                    {"shot_id": 20, "source_path": "film.mp4", "film": "Film A", "source_start_ms": 5000, "score": 0.65},
                    {"shot_id": 30, "source_path": "film.mp4", "film": "Film A", "source_start_ms": 9000, "score": 0.60},
                ],
            ),
            TimelineClip(
                2, "0002_ch01.mp4", "ch01", 72, 144, "Second line",
                source_path="film.mp4", source_start_ms=9000, status="assigned", render_status="ok",
                film="Film A", shot_id=30, match_score=0.75, confidence="ok",
            ),
        ],
    )
    tl.save(proj)

    state = UIState(default_library=lib_dir, initial_project=proj)
    server = create_server("127.0.0.1", 0, state)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert "AI Movie Auto Editor" in r.read().decode("utf-8")

        st, cfg = _http_json(f"{base}/api/config")
        assert st == 200
        assert {m["name"] for m in cfg["modes"]} == {"top15", "review", "cinematic", "classic", "doc_external", "memorial"}
        assert "cli" in cfg["vlm_providers"] and "gemini" in cfg["vlm_providers"]

        st, pdata = _http_json(f"{base}/api/project?" + urllib.parse.urlencode({"out": str(proj)}))
        assert st == 200 and pdata["clips_count"] == 2
        assert len(pdata["clips"][0]["alternatives"]) == 2

        # Swap clip 1 -> alt_index 0 (shot_id=20): succeeds & marks pending
        st, sw = _http_json(f"{base}/api/clip/swap", "POST", {"out": str(proj), "clip_id": 1, "alt_index": 0})
        assert st == 200 and sw["shot_id"] == 20
        tl_reloaded = Timeline.load(proj)
        assert tl_reloaded.clips[0].shot_id == 20
        assert tl_reloaded.clips[0].render_status == "pending"
        assert tl_reloaded.clips[0].vlm_status == "swapped"

        # Swap clip 1 -> shot_id=30 (currently used by clip 2): rejected 409 Conflict!
        alt_30 = next(i for i, a in enumerate(tl_reloaded.clips[0].alternatives) if a["shot_id"] == 30)
        st, err = _http_json(f"{base}/api/clip/swap", "POST", {"out": str(proj), "clip_id": 1, "alt_index": alt_30})
        assert st == 409 and "no-repeat" in err["error"]

        # Lock clip 1
        st, lk = _http_json(f"{base}/api/clip/lock", "POST", {"out": str(proj), "clip_id": 1, "locked": True})
        assert st == 200 and lk["locked"] is True
        assert Timeline.load(proj).clips[0].locked is True

        # File Range 206 streaming works inside allowed project
        req = urllib.request.Request(
            f"{base}/api/file?" + urllib.parse.urlencode({"path": str(sample_mp4)}),
            headers={"Range": "bytes=0-9"},
        )
        with urllib.request.urlopen(req) as rf:
            assert rf.status == 206
            assert rf.headers.get("Content-Range") == "bytes 0-9/36"
            assert rf.read() == b"0123456789"

        # Path outside allowed roots is rejected 403
        try:
            urllib.request.urlopen(f"{base}/api/file?" + urllib.parse.urlencode({"path": str(outside)}))
            raise AssertionError("expected 403 for outside path")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
    finally:
        server.shutdown()
        server.server_close()
        if outside_created:
            outside.unlink(missing_ok=True)
