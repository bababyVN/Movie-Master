"""Cinema Tribute Engine: Beat-Sync analysis, Shot/Motion indexing, Color LUTs, and CapCut Stem/Clip packs."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.signal import butter, fftconvolve, find_peaks, istft, sosfiltfilt, stft

from .media import find_tool, run_tool
from .render import RenderSettings, concat_master, mux_voice, render_timeline
from .timebase import round_half_up
from .timeline import Timeline, TimelineClip, atomic_write_text

try:
    from scenedetect import ContentDetector, SceneManager, open_video
except ImportError:  # pragma: no cover - optional runtime guard
    ContentDetector = None
    SceneManager = None
    open_video = None


CINEMA_LOOKS: dict[str, str] = {
    "nolan_imax": "eq=contrast=1.07:brightness=-0.01:saturation=0.95,colorbalance=rs=-0.02:bs=0.03:rh=0.02:bh=-0.01",
    "teal_amber": "eq=contrast=1.10:saturation=1.06,colorbalance=rs=-0.08:gs=0.01:bs=0.09:rh=0.07:gh=0.02:bh=-0.06",
    "noir_slate": "eq=contrast=1.12:brightness=-0.03:saturation=0.68,colorbalance=rs=-0.05:gs=0.0:bs=0.07:rh=-0.01:bh=0.02",
}


@dataclass
class BeatTrackAnalysis:
    """Rhythmic structure and percussion onset markers extracted from music audio."""

    duration_ms: int
    tempo_bpm: float
    beat_times_ms: list[int] = field(default_factory=list)
    downbeats_ms: list[int] = field(default_factory=list)
    drop_times_ms: list[int] = field(default_factory=list)
    energy_curve: list[float] = field(default_factory=list)


@dataclass
class FilmShot:
    """Single camera shot metadata indexed from a clean film source."""

    shot_id: int
    source_path: str
    start_ms: int
    end_ms: int
    duration_s: float
    mean_luma: float
    motion_score: float
    motion_dir: str
    has_speech: bool
    lip_flap_risk: bool
    width: int = 1920
    height: int = 1080


def _read_wav_mono_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


def _read_wav_stereo_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 1:
        return np.column_stack([arr, arr]), sr
    return arr.reshape(-1, ch)[:, :2], sr


def _write_wav_stereo_s16(out_path: Path, arr: np.ndarray, sample_rate: int = 24000) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    tmp = out_path.with_name(out_path.name + ".part.wav")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    tmp.replace(out_path)


def _extract_mono_wav(media_path: Path, dst_wav: Path, sample_rate: int = 24000) -> None:
    cmd = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(media_path), "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst_wav),
    ]
    res = run_tool(cmd)
    if res.returncode != 0 or not dst_wav.is_file():
        raise RuntimeError(f"ffmpeg extract failed for {media_path}: {res.stderr.strip()[-300:]}")


def analyze_music_beats(audio_path: Path, *, sample_rate: int = 24000) -> BeatTrackAnalysis:
    """Detect rhythmic beats, heavy percussion downbeats, and trailer drops via spectral/sub-bass flux."""
    audio_path = Path(audio_path)
    if audio_path.suffix.lower() == ".wav":
        y, sr = _read_wav_mono_f32(audio_path)
    else:
        with tempfile.TemporaryDirectory(prefix="ame_beat_") as tmp:
            w = Path(tmp) / "track.wav"
            _extract_mono_wav(audio_path, w, sample_rate=sample_rate)
            y, sr = _read_wav_mono_f32(w)

    duration_ms = int(round(len(y) * 1000.0 / sr))
    if len(y) < sr // 4:
        return BeatTrackAnalysis(duration_ms=duration_ms, tempo_bpm=120.0)

    hop_s = 0.01  # 10ms resolution -> 100 Hz envelope
    nperseg = min(len(y), int(0.04 * sr))
    noverlap = max(0, nperseg - int(round(hop_s * sr)))
    freqs, times, Zxx = stft(y, fs=sr, nperseg=nperseg, noverlap=noverlap, padded=False)
    mag = np.abs(Zxx)

    # Full-band + low-percussion positive spectral flux
    low_mask = (freqs >= 25.0) & (freqs <= 180.0)
    flux_all = np.maximum(0.0, np.diff(mag, axis=1, prepend=mag[:, :1])).sum(axis=0)
    flux_low = np.maximum(0.0, np.diff(mag[low_mask], axis=1, prepend=mag[low_mask, :1])).sum(axis=0)
    onset_env = 0.55 * (flux_low / (np.max(flux_low) + 1e-8)) + 0.45 * (flux_all / (np.max(flux_all) + 1e-8))

    # Sub-bass RMS envelope for trailer drops
    sos = butter(3, [25.0, 160.0], btype="bandpass", fs=sr, output="sos")
    y_sub = sosfiltfilt(sos, y)
    hop = max(1, int(round(hop_s * sr)))
    n_frames = len(onset_env)
    rms_frames = np.array([
        float(np.sqrt(np.mean(y[min(i * hop, len(y) - 1) : min((i + 1) * hop, len(y))] ** 2) + 1e-10))
        for i in range(n_frames)
    ])
    sub_rms = np.array([
        float(np.sqrt(np.mean(y_sub[min(i * hop, len(y_sub) - 1) : min((i + 1) * hop, len(y_sub))] ** 2) + 1e-10))
        for i in range(n_frames)
    ])

    med = float(np.median(onset_env)) + 1e-6
    beats_idx, props = find_peaks(onset_env, height=max(0.14, med * 1.65), prominence=max(0.08, med * 0.9), distance=26)
    down_idx, _ = find_peaks(
        0.7 * onset_env + 0.3 * (sub_rms / (np.max(sub_rms) + 1e-8)),
        height=max(0.28, med * 2.5),
        prominence=max(0.16, med * 1.4),
        distance=72,
    )

    beat_ms = [int(round(times[i] * 1000)) for i in beats_idx]
    down_ms = [int(round(times[i] * 1000)) for i in down_idx]

    # Estimate global tempo from inter-beat intervals inside [55..175 BPM]
    tempo_bpm = 110.0
    if len(beat_ms) >= 3:
        ibis = np.diff(beat_ms)
        valid = ibis[(ibis >= 340) & (ibis <= 1100)]
        if len(valid):
            tempo_bpm = round(float(60000.0 / np.median(valid)), 1)

    # Detect trailer drops: quiet valley followed by sharp surge
    drops_ms: list[int] = []
    win_pre = 35
    win_post = 20
    for idx in range(win_pre, n_frames - win_post, 5):
        pre_db = 20.0 * math.log10(float(np.mean(rms_frames[idx - win_pre : idx])) + 1e-7)
        post_db = 20.0 * math.log10(float(np.max(rms_frames[idx : idx + win_post])) + 1e-7)
        if pre_db < -26.0 and (post_db - pre_db) >= 10.5:
            t_ms = int(round(times[idx] * 1000))
            if not drops_ms or (t_ms - drops_ms[-1]) > 1500:
                drops_ms.append(t_ms)

    # 250ms normalized energy curve
    step_250 = 25
    raw_e = [float(np.mean(rms_frames[k : k + step_250])) for k in range(0, n_frames, step_250)]
    e_max = max(raw_e) if raw_e else 1.0
    energy_curve = [round(v / (e_max + 1e-8), 3) for v in raw_e]

    return BeatTrackAnalysis(
        duration_ms=duration_ms,
        tempo_bpm=tempo_bpm,
        beat_times_ms=beat_ms,
        downbeats_ms=down_ms,
        drop_times_ms=drops_ms,
        energy_curve=energy_curve,
    )


def quantize_cuts_to_beats(
    cut_points_ms: list[int],
    beats_ms: list[int],
    *,
    tolerance_ms: int = 260,
    min_gap_ms: int = 450,
    fps: Fraction | str = Fraction(24, 1),
) -> list[int]:
    """Snap cut boundaries onto nearby rhythmic beats, aligned strictly to exact video frames."""
    fps_frac = Fraction(fps) if isinstance(fps, str) else fps
    snapped: list[int] = []
    for c_ms in cut_points_ms:
        best = c_ms
        best_dist = tolerance_ms + 1
        for b in beats_ms:
            d = abs(b - c_ms)
            if d <= tolerance_ms and d < best_dist:
                best = b
                best_dist = d
        frame_idx = round_half_up(Fraction(best) * fps_frac / 1000)
        aligned_ms = int(round_half_up(Fraction(frame_idx) * 1000 / fps_frac))
        if not snapped or (aligned_ms - snapped[-1]) >= min_gap_ms:
            snapped.append(aligned_ms)
    return snapped


def compose_multi_song_score(
    tracks: list[dict[str, Any]],
    out_wav: Path,
    *,
    sample_rate: int = 24000,
    target_lufs: float = -18.0,
) -> tuple[Path, BeatTrackAnalysis]:
    """Loudness-normalize and crossfade multiple music tracks (e.g. Act 1 -> Act 2 -> Act 3) with optional drops."""
    out_wav = Path(out_wav)
    pieces: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="ame_score_") as tmp:
        tmp_dir = Path(tmp)
        for idx, tr in enumerate(tracks):
            src = Path(tr["path"])
            ss = float(tr.get("start_s", 0.0))
            dur = float(tr["duration_s"])
            norm_wav = tmp_dir / f"seg_{idx:02d}.wav"
            cmd = [
                find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                "-ar", str(sample_rate), "-ac", "2",
                "-af", f"loudnorm=I={target_lufs}:TP=-2.0:LRA=9",
                "-c:a", "pcm_s16le", str(norm_wav),
            ]
            res = run_tool(cmd)
            if res.returncode != 0 or not norm_wav.is_file():
                raise RuntimeError(f"Music normalize failed for {src}: {res.stderr.strip()[-250:]}")
            arr, _ = _read_wav_stereo_f32(norm_wav)
            target_n = int(round(dur * sample_rate))
            if len(arr) < target_n:
                arr = np.vstack([arr, np.zeros((target_n - len(arr), 2), dtype=np.float32)])
            else:
                arr = arr[:target_n]

            fade_in_n = int(round(float(tr.get("fade_in_ms", 250)) * sample_rate / 1000))
            if fade_in_n > 0 and fade_in_n < len(arr):
                arr[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)[:, None]

            fade_out_n = int(round(float(tr.get("fade_out_ms", 0)) * sample_rate / 1000))
            if fade_out_n > 0 and fade_out_n < len(arr):
                arr[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]

            pre_drop_ms = int(tr.get("pre_drop_breath_ms", 0))
            xfade_ms = int(tr.get("crossfade_prev_ms", 0))

            if idx == 0:
                pieces.append(arr)
            elif pre_drop_ms > 0:
                # Hard cinematic breath cut before Act climax
                prev = pieces[-1]
                tail_cut = min(int(0.06 * sample_rate), len(prev) // 4)
                if tail_cut > 0:
                    prev[-tail_cut:] *= np.linspace(1.0, 0.0, tail_cut, dtype=np.float32)[:, None]
                silence = np.zeros((int(round(pre_drop_ms * sample_rate / 1000)), 2), dtype=np.float32)
                pieces.append(silence)
                pieces.append(arr)
            elif xfade_ms > 0:
                xf_n = min(int(round(xfade_ms * sample_rate / 1000)), len(pieces[-1]) // 2, len(arr) // 2)
                t = np.linspace(0.0, np.pi * 0.5, xf_n, dtype=np.float32)[:, None]
                blended = pieces[-1][-xf_n:] * np.cos(t) + arr[:xf_n] * np.sin(t)
                pieces[-1] = pieces[-1][:-xf_n]
                pieces.append(blended)
                pieces.append(arr[xf_n:])
            else:
                pieces.append(arr)

    full = np.vstack(pieces) if pieces else np.zeros((sample_rate, 2), dtype=np.float32)
    _write_wav_stereo_s16(out_wav, full, sample_rate=sample_rate)
    return out_wav, analyze_music_beats(out_wav, sample_rate=sample_rate)


def _classify_shot_visuals(
    cap: cv2.VideoCapture,
    start_ms: int,
    end_ms: int,
    face_cascade: cv2.CascadeClassifier | None,
) -> tuple[float, float, str, bool]:
    """Sample frames inside one camera shot to measure brightness, optical-flow motion, direction, and faces."""
    dur = max(1, end_ms - start_ms)
    probes = [start_ms + int(dur * p) for p in (0.18, 0.42, 0.66, 0.86)]
    grays: list[np.ndarray] = []
    lumas: list[float] = []
    has_face = False

    for ms in probes:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ms))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        small = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        grays.append(gray)
        lumas.append(float(np.mean(gray)))
        if face_cascade is not None and not has_face:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=3, minSize=(18, 18))
            if len(faces) > 0:
                has_face = True

    mean_luma = float(np.mean(lumas)) if lumas else 0.0
    if len(grays) < 2:
        return round(mean_luma, 2), 0.0, "static", has_face

    mags: list[float] = []
    dxs: list[float] = []
    divs: list[float] = []
    h, w = grays[0].shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5

    for a, b in zip(grays[:-1], grays[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 9, 2, 5, 1.1, 0)
        fx, fy = flow[..., 0], flow[..., 1]
        mags.append(float(np.mean(np.hypot(fx, fy))))
        dxs.append(float(np.mean(fx)))
        radial = ((xx - cx) * fx + (yy - cy) * fy) / (np.hypot(xx - cx, yy - cy) + 1.0)
        divs.append(float(np.mean(radial)))

    raw_motion = float(np.mean(mags)) if mags else 0.0
    motion_score = round(min(1.0, raw_motion / 3.5), 3)
    mean_dx = float(np.mean(dxs))
    mean_div = float(np.mean(divs))

    if raw_motion < 0.35:
        motion_dir = "static"
    elif abs(mean_dx) >= max(0.35, abs(mean_div) * 1.1):
        motion_dir = "right" if mean_dx > 0 else "left"
    elif abs(mean_div) >= 0.25:
        motion_dir = "in" if mean_div > 0 else "out"
    else:
        motion_dir = "action"

    return round(mean_luma, 2), motion_score, motion_dir, has_face


def index_film_shots(
    media_paths: list[Path],
    cache_dir: Path,
    *,
    transcript_dir: Path | None = None,
    min_shot_ms: int = 700,
    content_threshold: float = 27.0,
) -> dict[str, list[dict[str, Any]]]:
    """Split each movie/clip into single camera shots and index visual motion, luma, faces, and speech overlap."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    face_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(face_xml)) if face_xml.is_file() else None

    result: dict[str, list[dict[str, Any]]] = {}
    for mp in media_paths:
        mp = Path(mp)
        if not mp.is_file():
            continue
        out_json = cache_dir / f"{mp.stem}.shots.json"
        if out_json.is_file():
            result[str(mp)] = json.loads(out_json.read_text(encoding="utf-8"))
            continue

        speech_spans: list[tuple[int, int]] = []
        if transcript_dir:
            t_file = Path(transcript_dir) / f"{mp.stem}.transcript.json"
            if t_file.is_file():
                for seg in json.loads(t_file.read_text(encoding="utf-8")):
                    speech_spans.append((int(seg["start_ms"]), int(seg["end_ms"])))

        boundaries: list[tuple[int, int]] = []
        if open_video is not None and SceneManager is not None and ContentDetector is not None:
            video = open_video(str(mp))
            sm = SceneManager()
            sm.add_detector(ContentDetector(threshold=content_threshold, min_scene_len=12))
            sm.detect_scenes(video=video, show_progress=False)
            for s, e in sm.get_scene_list():
                a_ms = int(round(s.get_seconds() * 1000))
                b_ms = int(round(e.get_seconds() * 1000))
                if b_ms - a_ms >= min_shot_ms:
                    boundaries.append((a_ms, b_ms))

        cap = cv2.VideoCapture(str(mp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur_ms = int(round((total_frames / fps) * 1000)) if total_frames > 0 else 0
        if not boundaries and dur_ms >= min_shot_ms:
            boundaries = [(0, dur_ms)]

        shots: list[dict[str, Any]] = []
        for sid, (a_ms, b_ms) in enumerate(boundaries, 1):
            luma, m_score, m_dir, has_face = _classify_shot_visuals(cap, a_ms, b_ms, face_cascade)
            has_speech = any(min(b_ms, sb) - max(a_ms, sa) >= 250 for sa, sb in speech_spans)
            shots.append(asdict(FilmShot(
                shot_id=sid,
                source_path=str(mp),
                start_ms=a_ms,
                end_ms=b_ms,
                duration_s=round((b_ms - a_ms) / 1000.0, 3),
                mean_luma=luma,
                motion_score=m_score,
                motion_dir=m_dir,
                has_speech=has_speech,
                lip_flap_risk=bool(has_face and has_speech),
                width=vid_w,
                height=vid_h,
            )))
        cap.release()
        atomic_write_text(out_json, json.dumps(shots, indent=2))
        result[str(mp)] = shots
    return result


def match_broll_to_beat_slots(
    shot_index: dict[str, list[dict[str, Any]]],
    slots: list[dict[str, Any]],
    *,
    min_luma: float = 16.0,
    min_width: int = 0,
    avoid_lip_flap: bool = True,
    max_end_guard_ms: int = 4000,
) -> list[dict[str, Any]]:
    """Select clean non-repeating B-roll shots matched by duration, energy, resolution, and flow continuity."""
    pool = [s for shots in shot_index.values() for s in shots]
    used_windows: dict[str, list[tuple[int, int]]] = {}
    selected: list[dict[str, Any]] = []
    prev_dir: str | None = None

    for slot in slots:
        req_s = float(slot["duration_s"])
        req_ms = int(round(req_s * 1000))
        target_e = float(slot.get("target_energy", 0.4))
        hint = (slot.get("film_hint") or "").lower()
        pref_dir = slot.get("prefer_dir") or prev_dir

        best_score = -1e9
        best_shot: dict[str, Any] | None = None
        for s in pool:
            if s["duration_s"] + 0.05 < req_s:
                continue
            if min_width > 0 and int(s.get("width", 1920)) < min_width:
                continue
            if s["mean_luma"] < min_luma:
                continue
            if avoid_lip_flap and s["lip_flap_risk"]:
                continue
            src = s["source_path"]
            # Penalize overlap with already chosen cuts
            overlap = any(
                min(s["end_ms"], ub) - max(s["start_ms"], ua) > 200
                for ua, ub in used_windows.get(src, [])
            )
            score = 1.0 - abs(s["motion_score"] - target_e)
            if not s["has_speech"]:
                score += 0.25
            if overlap:
                score -= 2.5
            if hint and hint in Path(src).stem.lower():
                score += 0.45
            if pref_dir and pref_dir != "static" and s["motion_dir"] == pref_dir:
                score += 0.22
            if score > best_score:
                best_score = score
                best_shot = s

        if best_shot is None and pool:
            best_shot = max(pool, key=lambda x: x["duration_s"])
        assert best_shot is not None, "shot_index cannot be empty"

        # Leave small head margin away from exact scene-cut transition
        head_pad = min(200, max(0, (best_shot["end_ms"] - best_shot["start_ms"] - req_ms) // 3))
        chosen_ss = best_shot["start_ms"] + head_pad
        used_windows.setdefault(best_shot["source_path"], []).append((chosen_ss, chosen_ss + req_ms))
        prev_dir = best_shot["motion_dir"]
        selected.append({
            "source_path": best_shot["source_path"],
            "source_start_ms": chosen_ss,
            "duration_s": req_s,
            "motion_score": best_shot["motion_score"],
            "motion_dir": best_shot["motion_dir"],
        })
    return selected


def apply_cinema_look(
    in_mp4: Path,
    out_mp4: Path,
    *,
    look: str = "nolan_imax",
    scope_239: bool = False,
    grain: float = 0.0,
    crf: int = 18,
    preset: str = "medium",
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Apply a unified cinema color preset, optional 2.39:1 scope matte, and light film grain."""
    in_mp4, out_mp4 = Path(in_mp4), Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    filters = [CINEMA_LOOKS.get(look, CINEMA_LOOKS["nolan_imax"])]
    if grain > 0.0:
        strength = max(1, min(12, int(round(grain * 8))))
        filters.append(f"noise=alls={strength}:allf=t")
    if scope_239:
        bar_h = max(2, int(round((height - width / 2.39) * 0.5)) & ~1)
        filters.append(f"drawbox=x=0:y=0:w={width}:h={bar_h}:color=black@1:t=fill")
        filters.append(f"drawbox=x=0:y={height - bar_h}:w={width}:h={bar_h}:color=black@1:t=fill")
    filters.append("format=yuv420p")

    tmp = out_mp4.with_name(out_mp4.name + ".part.mp4")
    cmd = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(in_mp4),
        "-vf", ",".join(filters),
        "-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-bf", "0", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart", "-f", "mp4", str(tmp),
    ]
    res = run_tool(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"apply_cinema_look failed: {res.stderr.strip()[-300:]}")
    tmp.replace(out_mp4)
    return out_mp4


def isolate_dialogue_vocals(
    arr: np.ndarray,
    sample_rate: int = 24000,
    *,
    strength: float = 0.80,
) -> np.ndarray:
    """Suppress wide-stereo movie score/ambience while preserving centered spoken dialogue cleanly."""
    if len(arr) < 512:
        return arr
    # Highpass below vocal fundamental (<135Hz removes rumbles & bass hits from film score)
    sos = butter(3, 135.0, btype="highpass", fs=sample_rate, output="sos")
    hp = sosfiltfilt(sos, arr, axis=0).astype(np.float32)

    mid = 0.5 * (hp[:, 0] + hp[:, 1])
    side = 0.5 * (hp[:, 0] - hp[:, 1])

    nperseg = min(1024, len(mid))
    noverlap = nperseg * 3 // 4
    freqs, _, Zm = stft(mid, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    _, _, Zs = stft(side, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    mag_m = np.abs(Zm)
    mag_s = np.abs(Zs)
    # Suppress side-heavy stereo orchestra relative to centered speech
    k = 1.6 * max(0.0, min(1.0, strength))
    ratio = (mag_m ** 2) / ((mag_m ** 2) + k * (mag_s ** 2) + 1e-10)
    # Boost preservation inside primary vocal presence band (220Hz - 4.5kHz)
    band = np.where((freqs >= 200.0) & (freqs <= 4600.0), 1.0, 0.55).astype(np.float32)[:, None]
    mask = np.clip(0.18 + 0.82 * ratio * band, 0.12, 1.0)
    _, clean_mid = istft(Zm * mask, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    clean_mid = clean_mid[: len(arr)].astype(np.float32)
    if len(clean_mid) < len(arr):
        clean_mid = np.pad(clean_mid, (0, len(arr) - len(clean_mid)))
    return np.column_stack([clean_mid, clean_mid])


def _render_source_slice(
    src_path: Path,
    start_ms: int,
    target_samples: int,
    sample_rate: int,
    gain_db: float,
    fade_ms: int,
    *,
    isolate_vocals: bool = True,
) -> np.ndarray:
    dur_s = target_samples / float(sample_rate)
    with tempfile.TemporaryDirectory(prefix="ame_src_") as tmp:
        w = Path(tmp) / "slice.wav"
        af = f"loudnorm=I=-16:TP=-1.5:LRA=11,volume={gain_db:+.2f}dB"
        cmd = [
            find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{start_ms / 1000.0:.3f}", "-t", f"{dur_s + 0.15:.3f}",
            "-i", str(src_path), "-vn", "-ar", str(sample_rate), "-ac", "2",
            "-af", af, "-c:a", "pcm_s16le", str(w),
        ]
        res = run_tool(cmd)
        if res.returncode != 0 or not w.is_file():
            return np.zeros((target_samples, 2), dtype=np.float32)
        arr, _ = _read_wav_stereo_f32(w)
    if len(arr) < target_samples:
        arr = np.vstack([arr, np.zeros((target_samples - len(arr), 2), dtype=np.float32)])
    else:
        arr = arr[:target_samples]
    if isolate_vocals:
        arr = isolate_dialogue_vocals(arr, sample_rate=sample_rate, strength=0.80)
        # Re-normalize dialogue loudness cleanly after score stripping
        rms = float(np.sqrt(np.mean(arr ** 2) + 1e-10))
        if rms > 1e-4:
            target_rms = 10.0 ** (-18.5 / 20.0)
            arr = np.clip(arr * min(3.2, target_rms / rms), -0.95, 0.95)
    fn = min(int(round(fade_ms * sample_rate / 1000)), target_samples // 4)
    if fn > 0:
        arr[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
        arr[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]
    return arr


def _resolve_narrator_block(
    clips: list[TimelineClip],
    start_idx: int,
    fps: Fraction,
    single_narrator: Path | None,
    per_clip_narrator: dict[int, Path | tuple[Path, int]],
) -> tuple[Path | None, int, int]:
    """Resolve source WAV, start offset (ms), and end clip index for a contiguous narrator block."""
    c = clips[start_idx]
    spec = per_clip_narrator.get(c.clip_id)
    if isinstance(spec, tuple):
        narr_src, base_ss, explicit = Path(spec[0]), int(spec[1]), True
    elif spec is not None:
        narr_src, base_ss, explicit = Path(spec), 0, True
    elif c.audio_source_path:
        narr_src = Path(c.audio_source_path)
        base_ss = int(c.audio_source_start_ms or 0)
        explicit = True
    else:
        narr_src = single_narrator
        base_ss = int(round_half_up(Fraction(c.start_frame) * 1000 / fps))
        explicit = False

    j = start_idx + 1
    while j < len(clips) and (clips[j].audio_mode or "source").lower() == "narrator":
        nxt = clips[j]
        nspec = per_clip_narrator.get(nxt.clip_id)
        if explicit:
            if isinstance(nspec, tuple):
                break
            nsrc = Path(nspec) if nspec is not None else (Path(nxt.audio_source_path) if nxt.audio_source_path else None)
            if nsrc != narr_src:
                break
        elif nxt.clip_id in per_clip_narrator or nxt.audio_source_path:
            break
        j += 1
    return narr_src, base_ss, j


def assemble_tribute_stems(
    timeline: Timeline,
    out_dir: Path,
    *,
    music_path: Path,
    sfx_events: list[tuple[float, Path | str, float]] | None = None,
    narrator_sources: dict[int, Path | tuple[Path, int]] | Path | None = None,
    sample_rate: int = 24000,
    music_source_db: float = -8.5,
    music_narrator_db: float = -10.5,
    music_montage_db: float = -3.0,
    music_pause_db: float = -4.5,
    ramp_ms: int = 700,
    isolate_vocals: bool = True,
) -> dict[str, Any]:
    """Build 3 (or 4 when narrator commentary is present) synced audio stems plus combined master mix."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = timeline.fps
    total_samples = int(round_half_up(Fraction(timeline.total_frames) * sample_rate / fps))

    dialogue_stem = np.zeros((total_samples, 2), dtype=np.float32)
    commentary_stem = np.zeros((total_samples, 2), dtype=np.float32)
    has_commentary = narrator_sources is not None
    single_narrator = Path(narrator_sources) if isinstance(narrator_sources, (str, Path)) else None
    per_clip_narrator = narrator_sources if isinstance(narrator_sources, dict) else {}

    env_gain = np.full(total_samples, 10.0 ** (music_montage_db / 20.0), dtype=np.float32)
    ramp_n = max(1, int(round(ramp_ms * sample_rate / 1000)))

    i = 0
    while i < len(timeline.clips):
        c = timeline.clips[i]
        mode = (c.audio_mode or "source").lower()
        s0 = int(round_half_up(Fraction(c.start_frame) * sample_rate / fps))
        if mode == "pause_ambient":
            s1 = int(round_half_up(Fraction(c.end_frame) * sample_rate / fps))
            env_gain[s0:s1] = 10.0 ** (music_pause_db / 20.0)
            i += 1
        elif mode == "montage":
            s1 = int(round_half_up(Fraction(c.end_frame) * sample_rate / fps))
            env_gain[s0:s1] = 10.0 ** (music_montage_db / 20.0)
            i += 1
        elif mode == "narrator":
            narr_src, base_ss, j = _resolve_narrator_block(timeline.clips, i, fps, single_narrator, per_clip_narrator)
            s1 = int(round_half_up(Fraction(timeline.clips[j - 1].end_frame) * sample_rate / fps))
            if narr_src and Path(narr_src).is_file():
                commentary_stem[s0:s1] = _render_source_slice(
                    Path(narr_src), base_ss, s1 - s0, sample_rate, c.audio_gain_db, 25, isolate_vocals=False
                )
            has_commentary = True
            env_gain[s0:s1] = 10.0 ** (music_narrator_db / 20.0)
            i = j
        else:
            # Merge contiguous L-Cut / J-Cut source spans sharing audio source
            a_src = c.audio_source_path or c.source_path
            base_ss = int(c.audio_source_start_ms if c.audio_source_start_ms is not None else c.source_start_ms)
            j = i + 1
            exp_ss = base_ss + int(round_half_up(Fraction(c.frames) * 1000 / fps))
            while j < len(timeline.clips):
                nx = timeline.clips[j]
                if (nx.audio_mode or "source").lower() != "source":
                    break
                nsrc = nx.audio_source_path or nx.source_path
                nss = int(nx.audio_source_start_ms if nx.audio_source_start_ms is not None else nx.source_start_ms)
                if nsrc != a_src or abs(nss - exp_ss) > 60:
                    break
                exp_ss += int(round_half_up(Fraction(nx.frames) * 1000 / fps))
                j += 1
            s1 = int(round_half_up(Fraction(timeline.clips[j - 1].end_frame) * sample_rate / fps))
            if a_src and Path(a_src).is_file():
                dialogue_stem[s0:s1] = _render_source_slice(
                    Path(a_src), base_ss, s1 - s0, sample_rate, c.audio_gain_db, 140, isolate_vocals=isolate_vocals
                )
            env_gain[s0:s1] = 10.0 ** (music_source_db / 20.0)
            i = j

    # Fast FFT moving-average envelope ramp (O(N log N) instead of O(N*M) direct convolve)
    kernel = np.hanning(ramp_n * 2).astype(np.float32)
    kernel /= np.sum(kernel)
    smooth_env = np.clip(fftconvolve(env_gain, kernel, mode="same"), 0.0, 1.0).astype(np.float32)

    music_arr, _ = _read_wav_stereo_f32(Path(music_path))
    if len(music_arr) < total_samples:
        music_arr = np.vstack([music_arr, np.zeros((total_samples - len(music_arr), 2), dtype=np.float32)])
    music_stem = music_arr[:total_samples] * smooth_env[:, None]

    sfx_stem = np.zeros((total_samples, 2), dtype=np.float32)
    for t_s, sfx_file, db in sfx_events or []:
        sp = Path(sfx_file)
        if not sp.is_file():
            continue
        s_arr, _ = _read_wav_stereo_f32(sp)
        lin = 10.0 ** (float(db) / 20.0)
        i0 = max(0, int(round(t_s * sample_rate)))
        take = min(len(s_arr), total_samples - i0)
        if take > 0:
            sfx_stem[i0 : i0 + take] += s_arr[:take] * lin

    master_mix = dialogue_stem + commentary_stem + music_stem + sfx_stem
    peak = float(np.max(np.abs(master_mix))) if total_samples else 0.0
    if peak > 0.92:
        master_mix *= 0.90 / peak

    p_dial = out_dir / "01_stem_dialogue.wav"
    p_mus = out_dir / "02_stem_music.wav"
    p_sfx = out_dir / "03_stem_sfx.wav"
    p_mix = out_dir / "master_mix.wav"
    _write_wav_stereo_s16(p_dial, dialogue_stem, sample_rate)
    _write_wav_stereo_s16(p_mus, music_stem, sample_rate)
    _write_wav_stereo_s16(p_sfx, sfx_stem, sample_rate)
    _write_wav_stereo_s16(p_mix, master_mix, sample_rate)

    res_dict: dict[str, Any] = {
        "total_samples": total_samples,
        "dialogue_stem": str(p_dial),
        "music_stem": str(p_mus),
        "sfx_stem": str(p_sfx),
        "master_mix": str(p_mix),
    }
    if has_commentary:
        p_comm = out_dir / "04_stem_essay_commentary.wav"
        _write_wav_stereo_s16(p_comm, commentary_stem, sample_rate)
        res_dict["commentary_stem"] = str(p_comm)
    return res_dict


def stitch_smooth_video(
    timeline: Timeline,
    clips_dir: Path,
    out_mp4: Path,
    *,
    transitions: list[tuple[str, float]] | None = None,
    settings: RenderSettings | None = None,
) -> Path:
    """Concatenate rendered clips using fast pairwise-batched xfade bridges (fade / fadeblack) without graph deadlock."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = float(timeline.fps)
    fps_int = int(round(fps))
    if settings is None:
        settings = RenderSettings(fps=timeline.fps, width=timeline.width, height=timeline.height, crf=18, preset="medium")

    n = len(timeline.clips)
    if n == 0:
        raise ValueError("Cannot stitch empty timeline")
    if n == 1:
        shutil.copy2(clips_dir / timeline.clips[0].filename, out_mp4)
        return out_mp4

    trans = transitions or [
        ("dissolve", 0.375) if timeline.clips[i].chapter == timeline.clips[i + 1].chapter else ("fadeblack", 0.50)
        for i in range(n - 1)
    ]

    # Fast pairwise transition-bridge stitching: trim middle bodies & render tiny 2-input xfade bridges
    # Clip i was rendered with tail_overlap[i] extra frames at the end when trans[i][0] != "cut".
    with tempfile.TemporaryDirectory(prefix="ame_xfade_") as tmp:
        tmp_dir = Path(tmp)
        pieces: list[Path] = []
        ov_frames = [
            int(round(trans[i][1] * fps)) if (i < n - 1 and trans[i][0] != "cut" and trans[i][1] > 0) else 0
            for i in range(n)
        ]

        def _trim_slice(src: Path, start_f: int, count_f: int, dst: Path) -> None:
            if count_f <= 0:
                return
            vf = f"trim=start_frame={start_f}:end_frame={start_f + count_f},setpts=PTS-STARTPTS,format=yuv420p"
            r = run_tool([
                find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                "-i", str(src), "-vf", vf,
                "-c:v", "libx264", "-crf", str(settings.crf), "-preset", settings.preset, "-bf", "0", "-pix_fmt", "yuv420p",
                "-r", str(fps_int), "-an", "-f", "mp4", str(dst),
            ])
            if r.returncode != 0:
                raise RuntimeError(f"trim_slice failed for {src.name}: {r.stderr.strip()[-250:]}")

        for i, c in enumerate(timeline.clips):
            src_i = clips_dir / c.filename
            prev_ov = ov_frames[i - 1] if i > 0 else 0
            next_ov = ov_frames[i]
            body_count = max(0, c.frames - prev_ov)
            if body_count > 0:
                body_p = tmp_dir / f"seg_{i:04d}_body.mp4"
                _trim_slice(src_i, prev_ov, body_count, body_p)
                pieces.append(body_p)

            if next_ov > 0 and i + 1 < n:
                nxt = timeline.clips[i + 1]
                src_next = clips_dir / nxt.filename
                ov_s = next_ov / fps
                xf_name = "fadeblack" if trans[i][0] == "fadeblack" else "fade"
                tail_start = c.frames  # exact end of clip i's body = start of its extra tail overlap
                bridge_p = tmp_dir / f"seg_{i:04d}_bridge.mp4"
                fc = (
                    f"[0:v]trim=start_frame={tail_start}:end_frame={tail_start + next_ov},setpts=PTS-STARTPTS,settb=1/{fps_int},fps={fps_int},format=yuv420p[ta];"
                    f"[1:v]trim=start_frame=0:end_frame={next_ov},setpts=PTS-STARTPTS,settb=1/{fps_int},fps={fps_int},format=yuv420p[hb];"
                    f"[ta][hb]xfade=transition={xf_name}:duration={ov_s:.6f}:offset=0[out]"
                )
                r = run_tool([
                    find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
                    "-i", str(src_i), "-i", str(src_next),
                    "-filter_complex", fc, "-map", "[out]",
                    "-frames:v", str(next_ov),
                    "-c:v", "libx264", "-crf", str(settings.crf), "-preset", settings.preset, "-bf", "0", "-pix_fmt", "yuv420p",
                    "-an", "-f", "mp4", str(bridge_p),
                ])
                if r.returncode != 0:
                    raise RuntimeError(f"xfade bridge failed at {i}: {r.stderr.strip()[-300:]}")
                pieces.append(bridge_p)

        cat_txt = tmp_dir / "pieces.txt"
        cat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in pieces) + "\n", encoding="utf-8")
        tmp_out = out_mp4.with_name(out_mp4.name + ".part.mp4")
        r = run_tool([
            find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(cat_txt), "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(tmp_out),
        ])
        if r.returncode != 0:
            raise RuntimeError(f"stitch concat failed: {r.stderr.strip()[-300:]}")
        tmp_out.replace(out_mp4)
    return out_mp4


def export_capcut_pack(
    timeline: Timeline,
    out_dir: Path,
    pack_dir: Path,
    *,
    music_path: Path,
    sfx_events: list[tuple[float, Path | str, float]] | None = None,
    narrator_sources: dict[int, Path | tuple[Path, int]] | Path | None = None,
    music_source_db: float = -8.5,
    music_narrator_db: float = -10.5,
    music_montage_db: float = -3.0,
    music_pause_db: float = -4.5,
    look: str = "nolan_imax",
    scope_239: bool = True,
    grain: float = 0.0,
    smooth_transitions: bool = True,
    isolate_vocals: bool = True,
    fade_in_s: float = 0.8,
    fade_out_s: float = 1.6,
    settings: RenderSettings | None = None,
    workers: int = 6,
) -> dict[str, Any]:
    """Render and package numbered frame-exact video clips + synced WAV stems ready for CapCut PC drag-and-drop."""
    out_dir, pack_dir = Path(out_dir), Path(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    if settings is None:
        settings = RenderSettings(fps=timeline.fps, width=timeline.width, height=timeline.height, crf=18, preset="medium")

    n = len(timeline.clips)
    fps_val = float(timeline.fps)
    trans: list[tuple[str, float]] = []
    if smooth_transitions and n > 1:
        for i in range(n - 1):
            c_a, c_b = timeline.clips[i], timeline.clips[i + 1]
            if c_a.chapter != c_b.chapter:
                trans.append(("fadeblack", 0.50))
            elif (c_a.frames / fps_val) < 1.65 and (c_b.frames / fps_val) < 1.65:
                trans.append(("cut", 0.0))
            else:
                trans.append(("dissolve", 0.375))

        # Render extended-tail clips so xfade consumes overlap frames WITHOUT shifting timeline timestamps!
        ext_clips: list[TimelineClip] = []
        cursor = 0
        for i, c in enumerate(timeline.clips):
            extra_f = int(round(trans[i][1] * fps_val)) if (i < n - 1 and trans[i][0] != "cut") else 0
            span_f = c.frames + extra_f
            ext_clips.append(TimelineClip(
                clip_id=c.clip_id,
                filename=c.filename,
                chapter=c.chapter,
                start_frame=cursor,
                end_frame=cursor + span_f,
                narration=c.narration,
                source_path=c.source_path,
                source_start_ms=c.source_start_ms,
                status=c.status,
                film=c.film,
                audio_mode=c.audio_mode,
                audio_gain_db=c.audio_gain_db,
                audio_source_path=c.audio_source_path,
                audio_source_start_ms=c.audio_source_start_ms,
                micro_zoom=c.micro_zoom,
                overlays=c.overlays,
            ))
            cursor += span_f
        render_tl = Timeline(
            fps=timeline.fps, width=timeline.width, height=timeline.height,
            total_frames=cursor, clips=ext_clips, srt_path=timeline.srt_path,
        )
        render_timeline(render_tl, out_dir, settings, workers=workers)
        stitched_raw = out_dir / "master_video_smooth.mp4"
        stitch_smooth_video(timeline, out_dir / "clips", stitched_raw, transitions=trans, settings=settings)
    else:
        render_timeline(timeline, out_dir, settings, workers=workers)
        concat_master(timeline, out_dir, settings)
        stitched_raw = out_dir / "master_video.mp4"

    stems = assemble_tribute_stems(
        timeline, pack_dir / "audio_stems",
        music_path=music_path, sfx_events=sfx_events,
        narrator_sources=narrator_sources,
        music_source_db=music_source_db, music_narrator_db=music_narrator_db,
        music_montage_db=music_montage_db, music_pause_db=music_pause_db,
        isolate_vocals=isolate_vocals,
    )

    clips_pack_dir = pack_dir / "video_clips"
    clips_pack_dir.mkdir(parents=True, exist_ok=True)
    edl_rows: list[dict[str, Any]] = []
    src_clips_dir = out_dir / "clips"
    for clip in timeline.clips:
        src_clip = src_clips_dir / clip.filename
        dst_clip = clips_pack_dir / clip.filename
        if look or scope_239 or grain > 0:
            apply_cinema_look(
                src_clip, dst_clip, look=look, scope_239=scope_239, grain=grain,
                crf=settings.crf, preset=settings.preset, width=settings.width, height=settings.height,
            )
        else:
            shutil.copy2(src_clip, dst_clip)
        edl_rows.append({
            "clip_id": clip.clip_id,
            "file": clip.filename,
            "chapter": clip.chapter,
            "start_s": round(float(Fraction(clip.start_frame) / timeline.fps), 3),
            "end_s": round(float(Fraction(clip.end_frame) / timeline.fps), 3),
            "audio_mode": clip.audio_mode,
            "film": clip.film,
        })

    graded_video = pack_dir / "tribute_video_graded.mp4"
    apply_cinema_look(
        stitched_raw, graded_video,
        look=look, scope_239=scope_239, grain=grain,
        crf=settings.crf, preset=settings.preset, width=settings.width, height=settings.height,
    )
    if fade_in_s > 0 or fade_out_s > 0:
        dur_s = float(Fraction(timeline.total_frames) / timeline.fps)
        fades = []
        if fade_in_s > 0:
            fades.append(f"fade=t=in:st=0:d={fade_in_s:.2f}")
        if fade_out_s > 0:
            fades.append(f"fade=t=out:st={max(0.0, dur_s - fade_out_s):.3f}:d={fade_out_s:.2f}")
        fades.append("format=yuv420p")
        faded_tmp = graded_video.with_name("tribute_video_graded_fade.mp4")
        res = run_tool([
            find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-i", str(graded_video), "-vf", ",".join(fades),
            "-c:v", "libx264", "-crf", str(settings.crf), "-preset", settings.preset, "-bf", "0", "-pix_fmt", "yuv420p",
            "-an", str(faded_tmp),
        ])
        if res.returncode == 0 and faded_tmp.is_file():
            faded_tmp.replace(graded_video)

    preview_mp4 = pack_dir / "tribute_preview_85pct.mp4"
    mux_voice(graded_video, Path(stems["master_mix"]), preview_mp4)

    (pack_dir / "capcut_edl.json").write_text(json.dumps(edl_rows, indent=2), encoding="utf-8")
    stem_desc = (
        "`01_stem_dialogue.wav`, `02_stem_music.wav`, `03_stem_sfx.wav`, `04_stem_essay_commentary.wav`"
        if "commentary_stem" in stems
        else "`01_stem_dialogue.wav`, `02_stem_music.wav`, `03_stem_sfx.wav`"
    )
    guide = (
        "# CAPCUT PC IMPORT PACK\n\n"
        f"- **Preview full:** `{preview_mp4.name}` ({len(timeline.clips)} clips, {timeline.total_frames} frames @ {timeline.fps}fps)\n"
        "- **Cach mo chinh nốt ~15% trong CapCut PC:**\n"
        "  1. Keo toan bo file trong `video_clips/` theo thu tu vao **Video Track 1** (bat dau tai `00:00:00`).\n"
        f"  2. Keo cac file trong `audio_stems/` ({stem_desc}) vao **Audio Track doc lap**, cung neo tai `00:00:00`.\n"
        "  3. Bat keyframe / cat thay truc tiep bat ky shot nao ban muon ma khong lam lech nhac hay thoai!\n"
    )
    (pack_dir / "CAPCUT_IMPORT_GUIDE.md").write_text(guide, encoding="utf-8")

    return {
        "preview_mp4": str(preview_mp4),
        "video_clips_dir": str(clips_pack_dir),
        "audio_stems": stems,
        "edl_json": str(pack_dir / "capcut_edl.json"),
    }


MOTIF_KEYWORDS: dict[str, tuple[str, ...]] = {
    "fall_resilience": ("fall", "pick ourselves up", "give up", "never", "bury", "save", "fight", "survive"),
    "time_memory": ("time", "years", "wait", "dream", "reality", "remember", "forget", "future", "past"),
    "sacrifice_truth": ("truth", "lie", "forgive", "cost", "terrible", "sacrifice", "price", "secret", "fool"),
    "home_farewell": ("home", "family", "kids", "father", "daughter", "goodbye", "peace", "happy", "leave"),
    "light_dark": ("night", "light", "dark", "burn", "rage", "star", "world", "earth", "hope"),
}


def build_dialogue_weave_catalog(
    transcript_dir: Path,
    *,
    min_words: int = 3,
) -> dict[str, Any]:
    """Organize all indexed film transcripts by narrative motif for coherent LLM dialogue weaving."""
    transcript_dir = Path(transcript_dir)
    entries: list[dict[str, Any]] = []
    by_motif: dict[str, list[dict[str, Any]]] = {k: [] for k in MOTIF_KEYWORDS}

    for tf in sorted(transcript_dir.glob("*.transcript.json")):
        stem = tf.name.replace(".transcript.json", "")
        segs = json.loads(tf.read_text(encoding="utf-8"))
        for idx, s in enumerate(segs):
            txt = (s.get("text") or "").strip()
            if len(txt.split()) < min_words:
                continue
            low = txt.lower()
            tags = [m for m, kws in MOTIF_KEYWORDS.items() if any(kw in low for kw in kws)]
            prev_txt = segs[idx - 1]["text"].strip() if idx > 0 else ""
            next_txt = segs[idx + 1]["text"].strip() if idx + 1 < len(segs) else ""
            item = {
                "film": stem,
                "start_ms": int(s["start_ms"]),
                "end_ms": int(s["end_ms"]),
                "duration_s": round((int(s["end_ms"]) - int(s["start_ms"])) / 1000.0, 2),
                "text": txt,
                "motifs": tags,
                "prev_context": prev_txt,
                "next_context": next_txt,
            }
            entries.append(item)
            for tag in tags:
                by_motif[tag].append(item)

    return {
        "total_lines": len(entries),
        "films_indexed": len(list(transcript_dir.glob("*.transcript.json"))),
        "by_motif": by_motif,
        "all_lines": entries,
    }


def audit_ypp_compliance(
    timeline: Timeline,
    *,
    max_uncut_source_s: float = 15.0,
    min_transformative_pct: float = 45.0,
) -> dict[str, Any]:
    """Audit a Timeline for YouTube YPP Reused Content resilience (commentary, L-Cuts, fast montage, max uncut span)."""
    fps = float(timeline.fps)
    total_s = float(Fraction(timeline.total_frames) / timeline.fps) if timeline.total_frames else 0.0
    narrator_s = 0.0
    lcut_source_s = 0.0
    montage_s = 0.0
    pause_s = 0.0
    straight_source_s = 0.0
    max_uncut = 0.0
    violations: list[dict[str, Any]] = []

    i = 0
    while i < len(timeline.clips):
        c = timeline.clips[i]
        mode = (c.audio_mode or "narrator").lower()
        dur_s = c.frames / fps
        if mode == "narrator":
            narrator_s += dur_s
            i += 1
        elif mode == "montage":
            montage_s += dur_s
            i += 1
        elif mode == "pause_ambient":
            pause_s += dur_s
            i += 1
        else:
            is_lcut = bool(
                (c.audio_source_path and c.audio_source_path != c.source_path)
                or (c.audio_source_start_ms is not None and c.audio_source_start_ms != c.source_start_ms)
            )
            if is_lcut:
                lcut_source_s += dur_s
                i += 1
            else:
                # Contiguous same-scene straight video+audio playback span
                run_s = dur_s
                j = i + 1
                exp_ss = (c.source_start_ms or 0) + int(round(dur_s * 1000))
                while j < len(timeline.clips):
                    nx = timeline.clips[j]
                    n_mode = (nx.audio_mode or "narrator").lower()
                    n_is_lcut = bool(
                        (nx.audio_source_path and nx.audio_source_path != nx.source_path)
                        or (nx.audio_source_start_ms is not None and nx.audio_source_start_ms != nx.source_start_ms)
                    )
                    if n_mode != "source" or n_is_lcut or nx.source_path != c.source_path or abs((nx.source_start_ms or 0) - exp_ss) > 80:
                        break
                    nd = nx.frames / fps
                    run_s += nd
                    exp_ss += int(round(nd * 1000))
                    j += 1
                straight_source_s += run_s
                if run_s > max_uncut:
                    max_uncut = run_s
                if run_s > max_uncut_source_s:
                    violations.append({
                        "clip_id": c.clip_id,
                        "chapter": c.chapter,
                        "source_path": Path(c.source_path or "").name,
                        "uncut_s": round(run_s, 2),
                    })
                i = j

    transform_s = narrator_s + lcut_source_s + montage_s
    transform_pct = round((transform_s / total_s * 100.0) if total_s > 0 else 0.0, 1)
    narrator_pct = round((narrator_s / total_s * 100.0) if total_s > 0 else 0.0, 1)
    ypp_ok = len(violations) == 0 and transform_pct >= min_transformative_pct

    return {
        "ypp_ok": ypp_ok,
        "total_s": round(total_s, 2),
        "narrator_pct": narrator_pct,
        "transformative_pct": transform_pct,
        "lcut_source_s": round(lcut_source_s, 2),
        "montage_s": round(montage_s, 2),
        "straight_source_s": round(straight_source_s, 2),
        "max_uncut_source_s": round(max_uncut, 2),
        "uncut_violations": violations,
    }
