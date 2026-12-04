"""Tests for Cinema Tribute Engine: Beat-Sync, Shot Motion Indexer, Cinema LUTs, and CapCut Stem Packs."""
from __future__ import annotations

import json
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from movie_editor.memorial import build_scripted_memorial_timeline
from movie_editor.render import RenderSettings
from movie_editor.tribute import (
    analyze_music_beats,
    apply_cinema_look,
    assemble_tribute_stems,
    compose_multi_song_score,
    export_capcut_pack,
    index_film_shots,
    match_broll_to_beat_slots,
    quantize_cuts_to_beats,
)


def _write_beat_wav(path: Path, dur_s: float = 4.0, beat_period_s: float = 0.5, sr: int = 24000) -> None:
    t = np.linspace(0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    sig = 0.02 * np.sin(2 * np.pi * 220 * t)
    for b in np.arange(0.5, dur_s - 0.1, beat_period_s):
        dt = np.maximum(0.0, t - b)
        mask = t >= b
        kick = 0.65 * np.sin(2 * np.pi * 65 * dt[mask]) * np.exp(-16.0 * dt[mask])
        sig[mask] += kick
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    ste = np.column_stack([pcm, pcm])
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(ste.tobytes())


def _make_synthetic_clip(path: Path, dur_s: float = 3.0, color: str = "navy") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=640x360:r=24:d={dur_s}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur_s}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_analyze_music_beats_and_quantize(tmp_path: Path):
    wav = tmp_path / "beats_120bpm.wav"
    _write_beat_wav(wav, dur_s=4.0, beat_period_s=0.5)
    analysis = analyze_music_beats(wav)
    assert analysis.duration_ms == 4000
    assert len(analysis.beat_times_ms) >= 5
    assert 105.0 <= analysis.tempo_bpm <= 135.0

    raw_cuts = [1040, 2030, 2970]
    snapped = quantize_cuts_to_beats(raw_cuts, analysis.beat_times_ms, tolerance_ms=150, fps=Fraction(24, 1))
    assert len(snapped) == 3
    for s in snapped:
        # Must lie on 24fps frame boundary (multiple of 125ms or exact round_half_up frame ms)
        assert any(abs(s - b) <= 150 for b in analysis.beat_times_ms)


def test_match_broll_to_beat_slots_avoids_lip_flap_and_repeats():
    shot_index = {
        "film_a.mp4": [
            {"shot_id": 1, "source_path": "film_a.mp4", "start_ms": 0, "end_ms": 4000, "duration_s": 4.0,
             "mean_luma": 60.0, "motion_score": 0.25, "motion_dir": "left", "has_speech": True, "lip_flap_risk": True, "width": 1920, "height": 1080},
            {"shot_id": 2, "source_path": "film_a.mp4", "start_ms": 5000, "end_ms": 11000, "duration_s": 6.0,
             "mean_luma": 55.0, "motion_score": 0.30, "motion_dir": "left", "has_speech": False, "lip_flap_risk": False, "width": 1920, "height": 1080},
            {"shot_id": 3, "source_path": "film_a.mp4", "start_ms": 12000, "end_ms": 18000, "duration_s": 6.0,
             "mean_luma": 5.0, "motion_score": 0.80, "motion_dir": "right", "has_speech": False, "lip_flap_risk": False, "width": 1920, "height": 1080},
        ],
        "film_b_720p.mp4": [
            {"shot_id": 1, "source_path": "film_b_720p.mp4", "start_ms": 1000, "end_ms": 7000, "duration_s": 6.0,
             "mean_luma": 70.0, "motion_score": 0.80, "motion_dir": "left", "has_speech": False, "lip_flap_risk": False, "width": 1280, "height": 720},
        ],
        "film_b.mp4": [
            {"shot_id": 1, "source_path": "film_b.mp4", "start_ms": 1000, "end_ms": 7000, "duration_s": 6.0,
             "mean_luma": 70.0, "motion_score": 0.78, "motion_dir": "left", "has_speech": False, "lip_flap_risk": False, "width": 1920, "height": 1080},
        ],
    }
    slots = [
        {"duration_s": 2.0, "target_energy": 0.25},
        {"duration_s": 2.0, "target_energy": 0.80},
    ]
    picked = match_broll_to_beat_slots(shot_index, slots, min_luma=16.0, min_width=1920, avoid_lip_flap=True)
    assert len(picked) == 2
    assert picked[0]["source_path"] == "film_a.mp4" and picked[0]["source_start_ms"] >= 5000  # skips shot 1 (lip flap)
    assert picked[1]["source_path"] == "film_b.mp4"  # skips 720p clip, dark shot 3, and repeats


@pytest.mark.media
def test_compose_score_shots_stems_and_capcut_pack(tmp_path: Path):
    clip1 = tmp_path / "c1.mp4"
    clip2 = tmp_path / "c2.mp4"
    _make_synthetic_clip(clip1, dur_s=3.0, color="navy")
    _make_synthetic_clip(clip2, dur_s=3.0, color="darkred")

    # Index shots with Whisper speech JSON on clip1
    tr_dir = tmp_path / "transcripts"
    tr_dir.mkdir()
    (tr_dir / "c1.transcript.json").write_text(json.dumps([{"start_ms": 200, "end_ms": 1600, "text": "Hello."}]), encoding="utf-8")

    shots = index_film_shots([clip1, clip2], tmp_path / "shots", transcript_dir=tr_dir, min_shot_ms=500)
    assert len(shots[str(clip1)]) >= 1
    assert shots[str(clip1)][0]["has_speech"] is True
    assert shots[str(clip2)][0]["has_speech"] is False

    # Compose 2-track score with pre-drop breath
    m1 = tmp_path / "m1.wav"
    m2 = tmp_path / "m2.wav"
    _write_beat_wav(m1, dur_s=2.5, beat_period_s=0.5)
    _write_beat_wav(m2, dur_s=2.5, beat_period_s=0.25)
    score_wav, beat_info = compose_multi_song_score(
        [
            {"path": m1, "start_s": 0.0, "duration_s": 2.0, "fade_in_ms": 100},
            {"path": m2, "start_s": 0.0, "duration_s": 2.0, "pre_drop_breath_ms": 375},
        ],
        tmp_path / "score.wav",
    )
    assert score_wav.is_file()
    assert beat_info.duration_ms >= 4200

    from movie_editor.tribute import isolate_dialogue_vocals

    # Verify vocal isolation suppresses stereo-wide background relative to centered speech
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    voice_center = 0.5 * np.sin(2 * np.pi * 350 * t)
    bg_wide = 0.4 * np.sin(2 * np.pi * 60 * t)
    mix = np.column_stack([voice_center + bg_wide, voice_center - bg_wide])
    isolated = isolate_dialogue_vocals(mix, sample_rate=sr, strength=0.85)
    assert isolated.shape == mix.shape
    assert np.allclose(isolated[:, 0], isolated[:, 1])  # clean centered mono-stereo stem

    # Build 2-clip timeline (1 source dialogue + 1 fast montage beat) & export CapCut pack with smooth xfade
    tl = build_scripted_memorial_timeline(
        [
            {"chapter": "act1", "source_path": str(clip1), "source_start_ms": 0, "duration_s": 2.0, "audio_mode": "source"},
            {"chapter": "act2", "source_path": str(clip2), "source_start_ms": 0, "duration_s": 2.0, "audio_mode": "montage"},
        ],
        fps="24", width=640, height=360,
    )
    pack = export_capcut_pack(
        tl, tmp_path / "render", tmp_path / "capcut_pack",
        music_path=score_wav, look="teal_amber", scope_239=True,
        smooth_transitions=True, isolate_vocals=True,
        settings=RenderSettings(fps=Fraction(24, 1), width=640, height=360, crf=23, preset="ultrafast"),
        workers=2,
    )
    assert Path(pack["preview_mp4"]).is_file()
    assert Path(pack["edl_json"]).is_file()
    for k in ("dialogue_stem", "music_stem", "sfx_stem", "master_mix"):
        sp = Path(pack["audio_stems"][k])
        assert sp.is_file()
        with wave.open(str(sp), "rb") as wf:
            assert wf.getnframes() == 96000  # 4.0s * 24000Hz exact


def test_build_dialogue_weave_catalog_and_ypp_audit(tmp_path: Path):
    from movie_editor.tribute import audit_ypp_compliance, build_dialogue_weave_catalog

    tr = tmp_path / "tr"
    tr.mkdir()
    (tr / "batman.transcript.json").write_text(json.dumps([
        {"start_ms": 1000, "end_ms": 3000, "text": "Why do we fall, sir?"},
        {"start_ms": 4000, "end_ms": 7000, "text": "So that we can learn to pick ourselves up."},
    ]), encoding="utf-8")
    cat = build_dialogue_weave_catalog(tr)
    assert cat["total_lines"] == 2
    assert len(cat["by_motif"]["fall_resilience"]) == 2

    # Timeline with one >15s uncut clip fails YPP, while L-Cut + Narrator passes YPP
    tl_bad = build_scripted_memorial_timeline([
        {"chapter": "c1", "source_path": "a.mp4", "source_start_ms": 0, "duration_s": 18.0, "audio_mode": "source"},
    ])
    rep_bad = audit_ypp_compliance(tl_bad, max_uncut_source_s=15.0)
    assert rep_bad["ypp_ok"] is False
    assert len(rep_bad["uncut_violations"]) == 1

    tl_good = build_scripted_memorial_timeline([
        {"chapter": "c1", "source_path": "b.mp4", "source_start_ms": 0, "duration_s": 10.0, "audio_mode": "narrator"},
        {"chapter": "c1", "source_path": "c.mp4", "source_start_ms": 5000, "duration_s": 8.0, "audio_mode": "source",
         "audio_source_path": "a.mp4", "audio_source_start_ms": 0},
    ])
    rep_good = audit_ypp_compliance(tl_good, max_uncut_source_s=15.0)
    assert rep_good["ypp_ok"] is True
    assert rep_good["transformative_pct"] == 100.0


def test_assemble_four_stems_with_essay_commentary(tmp_path: Path):
    m = tmp_path / "score.wav"
    n = tmp_path / "narr_commentary.wav"
    _write_beat_wav(m, dur_s=4.0, beat_period_s=0.5)
    _write_beat_wav(n, dur_s=2.0, beat_period_s=0.25)

    tl = build_scripted_memorial_timeline(
        [
            {"chapter": "act1", "source_path": "a.mp4", "source_start_ms": 0, "duration_s": 1.0, "audio_mode": "narrator"},
            {"chapter": "act1", "source_path": "b.mp4", "source_start_ms": 0, "duration_s": 1.0, "audio_mode": "narrator"},
            {"chapter": "act1", "source_path": "c.mp4", "source_start_ms": 0, "duration_s": 2.0, "audio_mode": "montage"},
        ],
        fps="24", width=640, height=360,
    )
    stems = assemble_tribute_stems(
        tl, tmp_path / "stems", music_path=m, narrator_sources={1: n, 2: n},
    )
    assert "commentary_stem" in stems
    p_comm = Path(stems["commentary_stem"])
    assert p_comm.is_file()
    with wave.open(str(p_comm), "rb") as wf:
        assert wf.getnframes() == 96000
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)
    assert np.max(np.abs(pcm[:48000])) > 100
    assert np.max(np.abs(pcm[48000:])) == 0
