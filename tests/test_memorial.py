"""Tests for Cinematic Memorial Documentary mode, GGFAMOUS parser/A-B-C export, and multi-source audio mixing."""
from fractions import Fraction
import json
import math
import shutil
import struct
import subprocess
import wave

import pytest

from movie_editor.memorial import (
    assemble_memorial_audio,
    build_scripted_memorial_timeline,
    detect_speech_spans,
    export_abc_outputs,
    parse_memorial_script,
    search_transcripts,
)
from movie_editor.modes import get_mode
from movie_editor.render import RenderSettings, concat_master, mux_voice, render_timeline, verify_clip
from movie_editor.timeline import Timeline

FPS = Fraction(24)

SAMPLE_SCRIPT = """
[NARRATOR — 12 SECONDS]
Anyone could have played Batman's butler. But Michael Caine gave Bruce Wayne warmth.

[MOVIE DIALOGUE INSERT]
Movie title: Batman Begins (2005)
Scene description: Alfred comforts Bruce inside the burned Wayne Manor ruins.
Character: Alfred Pennyworth
Dialogue context: "Why do we fall, Bruce? So we can learn to pick ourselves up."
Suggested duration: 6 seconds
Emotional purpose: Fatherly resilience.
Storytelling purpose: Payoff showing Caine's quiet warmth.
Source or timecode if verified: TBD

[CINEMATIC PAUSE]
Visual direction: Hold on Alfred's steady eyes as the ashes settle.
Suggested duration: 3 seconds
Audio direction: Subtle room ambience from scene.
Emotional purpose: Let the line linger.

[NARRATOR RESUMES]
He made the most powerful man in the room feel human again.

[ARCHIVE INTERVIEW INSERT]
Interview subject: Michael Caine
Interview context: London Q&A explaining Christopher Nolan's rule on reality.
Verified source: Film4 Summer Screen 2018
Suggested duration: 5 seconds
Information or emotion provided: Humor and insight behind Inception.

[TRANSITION]
Cut silently toward Interstellar's dust-covered porch.
"""


def test_memorial_mode_profile():
    m = get_mode("memorial")
    assert m.name == "memorial"
    assert m.segmentation.start_lead_ms == -150
    assert m.segmentation.max_ms >= 8000


def test_parse_script_counts_only_narrator_and_exports_abc(tmp_path):
    parsed = parse_memorial_script(SAMPLE_SCRIPT)
    tags = [s.tag for s in parsed.segments]
    assert tags == [
        "NARRATOR",
        "MOVIE DIALOGUE INSERT",
        "CINEMATIC PAUSE",
        "NARRATOR RESUMES",
        "ARCHIVE INTERVIEW INSERT",
        "TRANSITION",
    ]
    # 13 words in [NARRATOR] + 12 words in [NARRATOR RESUMES] = 25 words
    assert parsed.narrator_word_count == 25
    assert parsed.segments[1].audio_mode == "source"
    assert parsed.segments[2].audio_mode == "pause_ambient"
    assert parsed.segments[1].suggested_duration_s == 6.0

    outs = export_abc_outputs(parsed, tmp_path / "abc", target_words=25)
    assert "Anyone could have played" in outs["narrator"].read_text(encoding="utf-8")
    assert "Batman Begins" not in outs["narrator"].read_text(encoding="utf-8")
    c_data = json.loads(outs["footage_json"].read_text(encoding="utf-8"))
    assert c_data["narrator_word_count"] == 25
    assert len(c_data["inserts"]) == 3
    assert c_data["inserts"][0]["copyright_review_required"] is True
    assert c_data["inserts"][1]["copyright_review_required"] is False


def _rms_slice(wav_path, start_s: float, end_s: float) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        i0 = int(round(start_s * sr))
        i1 = int(round(end_s * sr))
        wf.setpos(i0)
        raw = wf.readframes(max(1, i1 - i0))
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    return math.sqrt(sum(x * x for x in samples) / max(1, len(samples)))


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
def test_memorial_audio_mixing_and_render_e2e(tmp_path):
    # Create synthetic movie clip (video + 880 Hz dialogue tone) and narrator TTS wav (440 Hz tone)
    movie_src = tmp_path / "alfred_scene.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=12",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=12",
        "-af", "volume=0.25",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(movie_src),
    ], check=True)

    narr_1 = tmp_path / "narr_1.wav"
    narr_4 = tmp_path / "narr_4.wav"
    for p in (narr_1, narr_4):
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=24000:duration=3",
            "-af", "volume=0.3", str(p),
        ], check=True)

    tl = build_scripted_memorial_timeline([
        {"chapter": "batman", "source_path": movie_src, "source_start_ms": 0, "duration_s": 2.0,
         "audio_mode": "narrator", "narration": "Anyone could have played Alfred."},
        {"chapter": "batman", "source_path": movie_src, "source_start_ms": 2000, "duration_s": 2.5,
         "audio_mode": "source", "narration": "[Dialogue] Why do we fall?"},
        {"chapter": "batman", "source_path": movie_src, "source_start_ms": 4500, "duration_s": 2.0,
         "audio_mode": "pause_ambient", "narration": "[Cinematic Pause]"},
        {"chapter": "batman", "source_path": movie_src, "source_start_ms": 7000, "duration_s": 2.0,
         "audio_mode": "narrator", "narration": "He made Bruce feel human again."},
    ], fps=FPS, width=320, height=180)
    out_dir = tmp_path / "out"
    tl.save(out_dir)
    tl_loaded = Timeline.load(out_dir)
    assert tl_loaded.clips[1].audio_mode == "source"
    assert tl_loaded.clips[2].audio_mode == "pause_ambient"

    settings = RenderSettings(FPS, 320, 180, crf=30, preset="ultrafast", threads_per_job=2)
    rep = render_timeline(tl_loaded, out_dir, settings, workers=2, progress=lambda _: None)
    assert rep["failed"] == 0
    master = concat_master(tl_loaded, out_dir, settings)
    assert master["ok"] and verify_clip(out_dir / "master_video.mp4", tl_loaded.total_frames, settings).ok

    mem_wav = out_dir / "memorial_audio.wav"
    mix = assemble_memorial_audio(tl_loaded, {1: narr_1, 4: narr_4}, mem_wav, sample_rate=24000)
    assert mix["total_samples"] == mix["expected_samples"]
    assert mix["source_clips"] == 1 and mix["pause_clips"] == 1 and mix["narrator_clips"] == 2

    # Source dialogue is audible and normalized; cinematic pause ambient is noticeably quieter than dialogue
    rms_narr = _rms_slice(mem_wav, 0.2, 1.8)
    rms_dlg = _rms_slice(mem_wav, 2.2, 4.3)
    rms_pause = _rms_slice(mem_wav, 4.7, 6.3)
    assert rms_narr > 1500
    assert rms_dlg > 1500
    assert rms_pause < rms_dlg * 0.55

    final_mp4 = out_dir / "master_with_voice.mp4"
    mux_voice(out_dir / "master_video.mp4", mem_wav, final_mp4)
    assert final_mp4.is_file() and final_mp4.stat().st_size > 10_000

    # With BGM score: verify pause swells above silent background & sample-exact duration preserved
    bgm_wav = tmp_path / "bgm.wav"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=24000:duration=5",
        "-af", "volume=0.25", str(bgm_wav),
    ], check=True)
    mem_bgm_wav = out_dir / "memorial_with_bgm.wav"
    mix_bgm = assemble_memorial_audio(
        tl_loaded, {1: narr_1, 4: narr_4}, mem_bgm_wav, sample_rate=24000,
        music_path=bgm_wav, music_narrator_db=-20.0, music_source_db=-40.0, music_pause_db=-10.0,
    )
    assert mix_bgm["has_music"] == 1 and mix_bgm["total_samples"] == mix_bgm["expected_samples"]
    assert _rms_slice(mem_bgm_wav, 4.9, 6.1) > _rms_slice(mem_wav, 4.9, 6.1) * 1.5
    spans = detect_speech_spans(narr_1, rms_thresh=300.0)
    assert len(spans) == 1 and spans[0][0] <= 40 and spans[0][1] >= 2900


@pytest.mark.media
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
def test_cross_scene_lcut_montage_and_transcript_search(tmp_path):
    # Film A carries Michael Caine's voice (660 Hz), Film B is silent visual footage
    film_a = tmp_path / "interstellar_voice.mp4"
    film_b = tmp_path / "batman_visual.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=6",
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=6",
        "-af", "volume=0.25", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(film_a),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=blue:size=320x180:rate=24:duration=6",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(film_b),
    ], check=True)

    # Visual Clip 1 from Film A + Visual Clip 2 from Film B, BOTH carrying continuous audio from Film A!
    tl = build_scripted_memorial_timeline([
        {"chapter": "montage", "source_path": film_a, "source_start_ms": 0, "duration_s": 2.0, "audio_mode": "source"},
        {"chapter": "montage", "source_path": film_b, "source_start_ms": 500, "duration_s": 2.0,
         "audio_mode": "source", "audio_source_path": film_a, "audio_source_start_ms": 2000},
    ], fps=FPS, width=320, height=180)
    out_wav = tmp_path / "lcut.wav"
    mix = assemble_memorial_audio(tl, None, out_wav, sample_rate=24000)
    assert mix["total_samples"] == mix["expected_samples"] == 96000
    # At the exact visual cut boundary (1.9s -> 2.1s), merged audio keeps high energy without dipping to silence!
    assert _rms_slice(out_wav, 1.90, 2.10) > 1500

    # Transcript search across indexed films finds exact quote & timestamp
    mock_idx = {
        str(film_a): [{"start_ms": 33160, "end_ms": 36060, "text": "Do not go gentle into that good night."}],
        str(film_b): [{"start_ms": 24000, "end_ms": 25380, "text": "Why do we fall, Bruce?"}],
    }
    hits = search_transcripts(mock_idx, "why do we fall")
    assert len(hits) == 1 and hits[0]["start_ms"] == 24000 and hits[0]["filename"] == "batman_visual.mp4"
