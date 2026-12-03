"""GGFAMOUS Cinematic Memorial Documentary script parser, A/B/C exporter, and multi-source audio mixer."""
from __future__ import annotations

import json
import re
import tempfile
import wave
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .media import ffprobe_json, find_tool, run_tool
from .timebase import format_seconds, parse_fps, round_half_up
from .timeline import Timeline, TimelineClip, atomic_write_text

_TAG_RE = re.compile(
    r"^\s*\[(?P<tag>NARRATOR\s+RESUMES|NARRATOR|MOVIE\s+DIALOGUE\s+INSERT|"
    r"ARCHIVE\s+INTERVIEW\s+INSERT|CINEMATIC\s+PAUSE|TRANSITION)"
    r"(?:\s*[—\-–:]\s*(?P<note>[^\]]+))?\]\s*(?P<tail>.*)$",
    re.IGNORECASE,
)

_DURATION_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE)

TAG_TO_AUDIO_MODE = {
    "NARRATOR": "narrator",
    "NARRATOR RESUMES": "narrator",
    "MOVIE DIALOGUE INSERT": "source",
    "ARCHIVE INTERVIEW INSERT": "source",
    "CINEMATIC PAUSE": "pause_ambient",
    "TRANSITION": "narrator",
}


@dataclass
class MemorialSegment:
    """Single structured beat parsed from a GGFAMOUS Cinematic Memorial script."""

    index: int
    tag: str
    note: str = ""
    text: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def is_narrator(self) -> bool:
        return self.tag in ("NARRATOR", "NARRATOR RESUMES")

    @property
    def audio_mode(self) -> str:
        return TAG_TO_AUDIO_MODE.get(self.tag, "narrator")

    @property
    def word_count(self) -> int:
        if not self.is_narrator:
            return 0
        return len(re.findall(r"\b[\w'’-]+\b", self.text))

    @property
    def suggested_duration_s(self) -> float | None:
        raw = self.meta.get("suggested duration") or self.note
        if not raw:
            return None
        m = _DURATION_NUM_RE.search(raw)
        return float(m.group(1)) if m else None


@dataclass
class MemorialScript:
    """Parsed GGFAMOUS Cinematic Memorial Documentary script."""

    segments: list[MemorialSegment] = field(default_factory=list)

    @property
    def narrator_word_count(self) -> int:
        return sum(s.word_count for s in self.segments)

    @property
    def clean_narrator_lines(self) -> list[str]:
        return [s.text.strip() for s in self.segments if s.is_narrator and s.text.strip()]

    @property
    def insert_segments(self) -> list[MemorialSegment]:
        return [s for s in self.segments if s.tag in ("MOVIE DIALOGUE INSERT", "ARCHIVE INTERVIEW INSERT", "CINEMATIC PAUSE")]


def parse_memorial_script(raw_text: str) -> MemorialScript:
    """Parse a script marked with GGFAMOUS Cinematic Memorial tags into structured segments."""
    segments: list[MemorialSegment] = []
    cur_tag: str | None = None
    cur_note = ""
    cur_lines: list[str] = []

    def flush() -> None:
        if cur_tag is None:
            return
        body_lines: list[str] = []
        meta: dict[str, str] = {}
        is_narr = cur_tag in ("NARRATOR", "NARRATOR RESUMES")
        for ln in cur_lines:
            s = ln.strip()
            if not s:
                if body_lines and is_narr:
                    body_lines.append("")
                continue
            if not is_narr and ":" in s and not s.startswith(("http://", "https://")):
                k, v = s.split(":", 1)
                key_l = k.strip().lower()
                if 1 <= len(key_l) <= 40:
                    meta[key_l] = v.strip()
                    continue
            body_lines.append(s)
        text = "\n".join(body_lines).strip()
        segments.append(MemorialSegment(index=len(segments) + 1, tag=cur_tag, note=cur_note, text=text, meta=meta))

    for line in raw_text.splitlines():
        m = _TAG_RE.match(line)
        if m:
            flush()
            cur_tag = re.sub(r"\s+", " ", m.group("tag").strip().upper())
            cur_note = (m.group("note") or "").strip()
            tail = (m.group("tail") or "").strip()
            cur_lines = [tail] if tail else []
        elif cur_tag is not None:
            cur_lines.append(line)
    flush()
    return MemorialScript(segments=segments)


def export_abc_outputs(script: MemorialScript, out_dir: Path, target_words: int | None = None) -> dict[str, Path]:
    """Export GGFAMOUS Final Output versions A (Master), B (Clean Narrator), and C (Footage & Dialogue List)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # A. MASTER EDITING SCRIPT
    master_lines = ["# A. MASTER EDITING SCRIPT", ""]
    master_lines.append(
        f"- **Narrator Word Count:** `{script.narrator_word_count}`"
        + (f" / target `{target_words}`" if target_words is not None else "")
    )
    master_lines.append("")
    for seg in script.segments:
        hdr = f"[{seg.tag}]" + (f" — {seg.note}" if seg.note else "")
        master_lines.append(hdr)
        for k, v in seg.meta.items():
            master_lines.append(f"{k.title()}: {v}")
        if seg.text:
            master_lines.append(seg.text)
        master_lines.append("")
    path_a = out_dir / "A_MASTER_EDITING_SCRIPT.md"
    atomic_write_text(path_a, "\n".join(master_lines))

    # B. CLEAN NARRATOR SCRIPT
    path_b = out_dir / "B_CLEAN_NARRATOR_SCRIPT.txt"
    atomic_write_text(path_b, "\n\n".join(script.clean_narrator_lines) + ("\n" if script.clean_narrator_lines else ""))

    # C. FOOTAGE & DIALOGUE LIST
    c_rows: list[dict] = []
    for seg in script.segments:
        if seg.tag in ("MOVIE DIALOGUE INSERT", "ARCHIVE INTERVIEW INSERT", "CINEMATIC PAUSE"):
            needs_rights = seg.tag in ("MOVIE DIALOGUE INSERT", "ARCHIVE INTERVIEW INSERT")
            c_rows.append({
                "segment_index": seg.index,
                "tag": seg.tag,
                "audio_mode": seg.audio_mode,
                "title": seg.meta.get("movie title") or seg.meta.get("film") or seg.meta.get("interview subject") or "",
                "character": seg.meta.get("character") or "",
                "suggested_duration_s": seg.suggested_duration_s,
                "source_or_timecode": seg.meta.get("source or timecode if verified") or seg.meta.get("verified source") or "TBD (verify footage)",
                "emotional_purpose": seg.meta.get("emotional purpose") or "",
                "storytelling_purpose": seg.meta.get("storytelling purpose") or seg.meta.get("information or emotion provided") or "",
                "copyright_review_required": needs_rights,
                "notes": seg.text or seg.note,
            })
    path_c_json = out_dir / "C_FOOTAGE_AND_DIALOGUE_LIST.json"
    atomic_write_text(path_c_json, json.dumps({
        "narrator_word_count": script.narrator_word_count,
        "target_words": target_words,
        "inserts": c_rows,
    }, indent=2, ensure_ascii=False))

    md_lines = [
        "# C. FOOTAGE & DIALOGUE LIST",
        "",
        "| # | Tag | Title / Subject | Suggested (s) | Audio Mode | Rights Review | Storytelling Purpose |",
        "|---:|---|---|---:|---|---|---|",
    ]
    for r in c_rows:
        md_lines.append(
            f"| {r['segment_index']} | {r['tag']} | {r['title']} | "
            f"{r['suggested_duration_s'] or ''} | {r['audio_mode']} | "
            f"{'YES' if r['copyright_review_required'] else 'Ambient'} | {r['storytelling_purpose']} |"
        )
    path_c_md = out_dir / "C_FOOTAGE_AND_DIALOGUE_LIST.md"
    atomic_write_text(path_c_md, "\n".join(md_lines) + "\n")

    return {"master": path_a, "narrator": path_b, "footage_json": path_c_json, "footage_md": path_c_md}


def _has_audio_stream(path: str | Path | None) -> bool:
    if not path or not Path(path).is_file():
        return False
    try:
        info = ffprobe_json(Path(path), "-select_streams", "a:0", "-show_entries", "stream=codec_type")
    except Exception:  # noqa: BLE001
        return False
    return bool(info.get("streams"))


def _write_silence_wav(out_wav: Path, samples: int, sample_rate: int, channels: int = 2) -> None:
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * (samples * channels))


def _render_audio_slice(
    out_wav: Path,
    *,
    src_path: str | Path | None,
    start_ms: int,
    target_samples: int,
    fps: Fraction,
    frames: int,
    sample_rate: int,
    loudnorm: bool,
    gain_db: float,
    fade_ms: int,
) -> bool:
    """Extract, normalize, fade, and sample-exact trim/pad one audio segment to PCM WAV."""
    if not _has_audio_stream(src_path):
        _write_silence_wav(out_wav, target_samples, sample_rate, channels=2)
        return False

    dur_s = float(Fraction(frames) / fps)
    fade_s = min(fade_ms / 1000.0, max(0.01, dur_s / 4.0))
    fade_out_st = max(0.0, dur_s - fade_s)
    chains: list[str] = []
    if loudnorm:
        chains.append("loudnorm=I=-16:TP=-1.5:LRA=9")
    chains.extend([f"aresample={sample_rate}", "aformat=sample_fmts=s16:channel_layouts=stereo"])
    if abs(gain_db) > 0.05:
        chains.append(f"volume={gain_db:.2f}dB")
    chains.append(f"afade=t=in:st=0:d={fade_s:.3f}")
    chains.append(f"afade=t=out:st={fade_out_st:.3f}:d={fade_s:.3f}")
    chains.append(f"apad=whole_len={target_samples}")
    chains.append(f"atrim=end_sample={target_samples}")

    ss = format_seconds(Fraction(max(0, start_ms), 1000))
    cmd = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-ss", ss, "-i", str(src_path),
        "-t", f"{dur_s:.6f}",
        "-vn", "-af", ",".join(chains),
        "-c:a", "pcm_s16le", "-ar", str(sample_rate), "-ac", "2",
        str(out_wav),
    ]
    res = run_tool(cmd)
    if res.returncode != 0 or not out_wav.is_file():
        _write_silence_wav(out_wav, target_samples, sample_rate, channels=2)
        return False
    return True


def _read_pcm_s16_stereo(wav_path: Path):
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return arr.reshape(-1, 2)


def _fit_pcm_s16_stereo(wav_path: Path, target_samples: int):
    import numpy as np

    arr = _read_pcm_s16_stereo(wav_path)
    if len(arr) >= target_samples:
        return arr[:target_samples]
    pad = np.zeros((target_samples - len(arr), 2), dtype=np.float32)
    return np.vstack([arr, pad])


def _mix_music_bed(
    fg_arr,
    music_path: Path,
    spans: list[tuple[int, int, str]],
    *,
    sample_rate: int,
    total_samples: int,
    music_narrator_db: float,
    music_source_db: float,
    music_pause_db: float,
    ramp_ms: int = 350,
    tmp_dir: Path,
):
    """Layer a looped normalized BGM bed under foreground audio with smooth per-mode ducking/swells."""
    import numpy as np

    bg_wav = tmp_dir / "bgm_looped.wav"
    dur_s = total_samples / sample_rate
    fade_edge = min(0.8, dur_s / 6.0)
    fade_out_st = max(0.0, dur_s - fade_edge)
    af = (
        f"loudnorm=I=-16:TP=-2.0:LRA=9,"
        f"aresample={sample_rate},aformat=sample_fmts=s16:channel_layouts=stereo,"
        f"afade=t=in:st=0:d={fade_edge:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_edge:.3f}"
    )
    res = run_tool([
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-stream_loop", "-1", "-i", str(music_path),
        "-t", f"{dur_s:.6f}", "-vn", "-af", af,
        "-c:a", "pcm_s16le", "-ar", str(sample_rate), "-ac", "2", str(bg_wav),
    ])
    if res.returncode != 0 or not bg_wav.is_file():
        raise RuntimeError(f"BGM preparation failed: {res.stderr.strip()[-400:]}")

    bg = _fit_pcm_s16_stereo(bg_wav, total_samples)
    db_map = {"narrator": music_narrator_db, "source": music_source_db, "pause_ambient": music_pause_db}
    gain_curve = np.empty(total_samples, dtype=np.float32)
    for s0, s1, mode in spans:
        gain_curve[s0:s1] = 10.0 ** (db_map.get(mode, music_narrator_db) / 20.0)
    win = max(1, int(round(sample_rate * ramp_ms / 1000.0)))
    if win > 1 and total_samples > win:
        kernel = np.hanning(win * 2 + 1)[1:-1].astype(np.float32)
        kernel /= kernel.sum()
        pad = len(kernel) // 2
        padded = np.pad(gain_curve, (pad, pad), mode="edge")
        gain_curve = np.convolve(padded, kernel, mode="valid")[:total_samples]
    return fg_arr + bg * gain_curve[:, None]


def _write_pcm_s16_stereo(out_wav: Path, arr, sample_rate: int) -> None:
    import numpy as np

    pcm = np.clip(arr, -32767.0, 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def assemble_memorial_audio(
    timeline: Timeline,
    narrator_sources: dict[int, Path] | Path | None,
    out_wav: Path,
    *,
    sample_rate: int = 24000,
    crossfade_ms: int = 50,
    pause_attenuate_db: float = -10.0,
    music_path: Path | None = None,
    music_narrator_db: float = -21.0,
    music_source_db: float = -36.0,
    music_pause_db: float = -14.0,
) -> dict[str, int]:
    """Assemble sample-exact memorial audio mixing narrator TTS, movie dialogue, pauses, and optional BGM score."""
    import numpy as np

    timeline.validate()
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    fps = timeline.fps

    single_narrator = Path(narrator_sources) if isinstance(narrator_sources, (str, Path)) else None
    per_clip_narrator = narrator_sources if isinstance(narrator_sources, dict) else {}

    counts = {"narrator_clips": 0, "source_clips": 0, "pause_clips": 0, "missing_audio_silenced": 0, "has_music": 0}
    expected_total_samples = round_half_up(Fraction(timeline.total_frames) * sample_rate / fps)

    with tempfile.TemporaryDirectory(prefix="ame_memorial_audio_") as tmp:
        tmp_dir = Path(tmp)
        slice_arrays = []
        spans: list[tuple[int, int, str]] = []
        cum_samples = 0

        i = 0
        while i < len(timeline.clips):
            clip = timeline.clips[i]
            mode = (clip.audio_mode or "narrator").lower()

            if mode == "pause_ambient":
                end_samples = round_half_up(Fraction(clip.end_frame) * sample_rate / fps)
                clip_samples = max(1, end_samples - cum_samples)
                s0 = cum_samples
                cum_samples = end_samples
                spans.append((s0, cum_samples, mode))
                slice_wav = tmp_dir / f"seg_{clip.clip_id:04d}.wav"
                a_src = clip.audio_source_path or clip.source_path
                a_ss = clip.audio_source_start_ms if clip.audio_source_start_ms is not None else (clip.source_start_ms or 0)
                counts["pause_clips"] += 1
                ok = _render_audio_slice(
                    slice_wav, src_path=a_src, start_ms=a_ss,
                    target_samples=clip_samples, fps=fps, frames=clip.frames, sample_rate=sample_rate,
                    loudnorm=False, gain_db=pause_attenuate_db + clip.audio_gain_db, fade_ms=max(100, crossfade_ms),
                )
                if not ok:
                    counts["missing_audio_silenced"] += 1
                slice_arrays.append(_fit_pcm_s16_stereo(slice_wav, clip_samples))
                i += 1
                continue

            if mode == "source":
                # Merge consecutive "source" clips forming one continuous L-cut/J-cut voiceover across different visuals
                def _src_audio_ref(c: TimelineClip) -> tuple[str | None, int]:
                    sp = c.audio_source_path or c.source_path
                    ss = c.audio_source_start_ms if c.audio_source_start_ms is not None else (c.source_start_ms or 0)
                    return sp, int(ss)

                a_src, base_ss = _src_audio_ref(clip)
                j = i + 1
                expected_next_ss = base_ss + round_half_up(Fraction(clip.frames) * 1000 / fps)
                while j < len(timeline.clips):
                    nxt = timeline.clips[j]
                    if (nxt.audio_mode or "narrator").lower() != "source":
                        break
                    nsrc, nss = _src_audio_ref(nxt)
                    if nsrc != a_src or abs(nss - expected_next_ss) > 60:
                        break
                    expected_next_ss += round_half_up(Fraction(nxt.frames) * 1000 / fps)
                    j += 1

                block_clips = timeline.clips[i:j]
                end_samples = round_half_up(Fraction(block_clips[-1].end_frame) * sample_rate / fps)
                block_samples = max(1, end_samples - cum_samples)
                s0 = cum_samples
                cum_samples = end_samples
                spans.append((s0, cum_samples, "source"))
                counts["source_clips"] += len(block_clips)
                slice_wav = tmp_dir / f"src_{block_clips[0].clip_id:04d}.wav"
                block_frames = sum(c.frames for c in block_clips)
                ok = _render_audio_slice(
                    slice_wav, src_path=a_src, start_ms=base_ss,
                    target_samples=block_samples, fps=fps, frames=block_frames, sample_rate=sample_rate,
                    loudnorm=True, gain_db=clip.audio_gain_db, fade_ms=crossfade_ms,
                )
                if not ok:
                    counts["missing_audio_silenced"] += len(block_clips)
                slice_arrays.append(_fit_pcm_s16_stereo(slice_wav, block_samples))
                i = j
                continue

            # Group consecutive narrator clips sharing the exact same per-clip WAV so multi-shot B-roll cuts have zero audio dips
            spec = per_clip_narrator.get(clip.clip_id)
            if isinstance(spec, tuple):
                narr_src, base_ss = Path(spec[0]), int(spec[1])
                has_explicit = True
            elif spec is not None:
                narr_src, base_ss = Path(spec), 0
                has_explicit = True
            else:
                narr_src = single_narrator
                base_ss = round_half_up(Fraction(clip.start_frame) * 1000 / fps)
                has_explicit = False

            j = i + 1
            if has_explicit:
                while j < len(timeline.clips):
                    nxt = timeline.clips[j]
                    if (nxt.audio_mode or "narrator").lower() != "narrator":
                        break
                    nspec = per_clip_narrator.get(nxt.clip_id)
                    nsrc = Path(nspec[0]) if isinstance(nspec, tuple) else (Path(nspec) if nspec is not None else None)
                    if nsrc != narr_src or isinstance(nspec, tuple):
                        break
                    j += 1
            else:
                while j < len(timeline.clips) and (timeline.clips[j].audio_mode or "narrator").lower() == "narrator" and timeline.clips[j].clip_id not in per_clip_narrator:
                    j += 1

            block_clips = timeline.clips[i:j]
            end_samples = round_half_up(Fraction(block_clips[-1].end_frame) * sample_rate / fps)
            block_samples = max(1, end_samples - cum_samples)
            s0 = cum_samples
            cum_samples = end_samples
            spans.append((s0, cum_samples, "narrator"))
            counts["narrator_clips"] += len(block_clips)
            slice_wav = tmp_dir / f"narr_{block_clips[0].clip_id:04d}.wav"
            block_frames = sum(c.frames for c in block_clips)
            ok = _render_audio_slice(
                slice_wav, src_path=narr_src, start_ms=base_ss,
                target_samples=block_samples, fps=fps, frames=block_frames, sample_rate=sample_rate,
                loudnorm=True, gain_db=clip.audio_gain_db, fade_ms=25,
            )
            if not ok:
                counts["missing_audio_silenced"] += len(block_clips)
            slice_arrays.append(_fit_pcm_s16_stereo(slice_wav, block_samples))
            i = j

        fg_arr = np.vstack(slice_arrays) if slice_arrays else np.zeros((0, 2), dtype=np.float32)
        if music_path and Path(music_path).is_file():
            counts["has_music"] = 1
            fg_arr = _mix_music_bed(
                fg_arr, Path(music_path), spans,
                sample_rate=sample_rate, total_samples=expected_total_samples,
                music_narrator_db=music_narrator_db, music_source_db=music_source_db, music_pause_db=music_pause_db,
                tmp_dir=tmp_dir,
            )

        tmp_out = out_wav.with_name(out_wav.name + ".part.wav")
        _write_pcm_s16_stereo(tmp_out, fg_arr, sample_rate)
        tmp_out.replace(out_wav)

    with wave.open(str(out_wav), "rb") as wf:
        actual_samples = wf.getnframes()
    counts["total_samples"] = actual_samples
    counts["expected_samples"] = expected_total_samples
    return counts


def detect_speech_spans(
    wav_path: Path,
    *,
    rms_thresh: float = 350.0,
    min_silence_ms: int = 180,
    frame_ms: int = 20,
) -> list[tuple[int, int]]:
    """Detect active speech spans (start_ms, end_ms) on clean narrator WAV audio."""
    import math
    import struct

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = struct.unpack(f"<{len(raw) // 2}h", raw)
    if ch > 1:
        arr = arr[::ch]
    win = max(1, int(sr * frame_ms / 1000))
    active = [
        math.sqrt(sum(x * x for x in arr[i : i + win]) / max(1, len(arr[i : i + win]))) > rms_thresh
        for i in range(0, len(arr), win)
    ]
    min_sil_frames = max(1, min_silence_ms // frame_ms)
    merged = active[:]
    i = 0
    while i < len(merged):
        if not merged[i]:
            j = i
            while j < len(merged) and not merged[j]:
                j += 1
            if 0 < i and j < len(merged) and (j - i) < min_sil_frames:
                for k in range(i, j):
                    merged[k] = True
            i = j
        else:
            i += 1
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(merged):
        if merged[i]:
            j = i
            while j < len(merged) and merged[j]:
                j += 1
            spans.append((i * frame_ms, j * frame_ms))
            i = j
        else:
            i += 1
    return spans


def transcribe_whisper_segments(media_path: Path, model_size: str = "base.en") -> list[dict]:
    """Extract speech segments + word-level timestamps directly from source audio using faster-whisper."""
    import numpy as np
    from faster_whisper import WhisperModel

    with tempfile.TemporaryDirectory(prefix="ame_whisper_") as tmp:
        wav = Path(tmp) / "audio16k.wav"
        res = run_tool([
            find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-i", str(media_path), "-ac", "1", "-ar", "16000", str(wav),
        ])
        if res.returncode != 0 or not wav.is_file():
            raise RuntimeError(f"ffmpeg audio extract failed for {media_path}: {res.stderr.strip()[-300:]}")
        with wave.open(str(wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(audio, word_timestamps=True, vad_filter=False)
    out: list[dict] = []
    for s in segs:
        out.append({
            "start_ms": int(round(s.start * 1000)),
            "end_ms": int(round(s.end * 1000)),
            "text": s.text.strip(),
            "words": [
                {"word": w.word.strip(), "start_ms": int(round(w.start * 1000)), "end_ms": int(round(w.end * 1000))}
                for w in (s.words or [])
            ],
        })
    return out


def index_source_transcripts(
    media_paths: list[Path],
    cache_dir: Path,
    model_size: str = "base.en",
) -> dict[str, list[dict]]:
    """Transcribe source films/interviews once and cache word-level transcripts for dialogue search & L/J-cuts."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, list[dict]] = {}
    for mp in media_paths:
        mp = Path(mp)
        if not mp.is_file():
            continue
        out_json = cache_dir / f"{mp.stem}.transcript.json"
        if out_json.is_file():
            index[str(mp)] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            segs = transcribe_whisper_segments(mp, model_size=model_size)
            atomic_write_text(out_json, json.dumps(segs, indent=2, ensure_ascii=False))
            index[str(mp)] = segs
    return index


def search_transcripts(transcript_index: dict[str, list[dict]], query: str) -> list[dict]:
    """Search dialogue quotes across all indexed films/interviews and return exact source_start_ms ranges."""
    terms = [t.lower() for t in re.findall(r"\w+", query) if t]
    hits: list[dict] = []
    for src_path, segs in transcript_index.items():
        for seg in segs:
            txt_l = seg["text"].lower()
            score = sum(1 for t in terms if t in txt_l)
            if score > 0 and (len(terms) == 1 or score >= max(2, len(terms) // 2)):
                hits.append({
                    "source_path": src_path,
                    "filename": Path(src_path).name,
                    "start_ms": seg["start_ms"],
                    "end_ms": seg["end_ms"],
                    "duration_s": round((seg["end_ms"] - seg["start_ms"]) / 1000.0, 2),
                    "score": score / len(terms),
                    "text": seg["text"],
                })
    hits.sort(key=lambda h: (-h["score"], h["filename"], h["start_ms"]))
    return hits


def build_scripted_memorial_timeline(
    items: list[dict],
    *,
    fps: Fraction | str = Fraction(24, 1),
    width: int = 1920,
    height: int = 1080,
) -> Timeline:
    """Build a frame-contiguous memorial Timeline from explicit narrator/dialogue/pause segment specs."""
    fps_frac = parse_fps(fps)
    clips: list[TimelineClip] = []
    cur_frame = 0
    for idx, item in enumerate(items, 1):
        dur_ms = int(round(float(item["duration_s"]) * 1000))
        end_frame = round_half_up(Fraction(round_half_up(Fraction(cur_frame) * 1000 / fps_frac) + dur_ms) * fps_frac / 1000)
        if end_frame <= cur_frame:
            end_frame = cur_frame + 1
        chapter = str(item.get("chapter") or "ch00")
        clips.append(TimelineClip(
            clip_id=idx,
            filename=f"{idx:04d}_{chapter}.mp4",
            chapter=chapter,
            start_frame=cur_frame,
            end_frame=end_frame,
            narration=str(item.get("narration") or ""),
            source_path=str(item.get("source_path") or "") or None,
            source_start_ms=int(item.get("source_start_ms", 0)),
            status="assigned" if item.get("source_path") else "placeholder",
            film=str(item.get("film") or "") or None,
            audio_mode=str(item.get("audio_mode") or "narrator"),
            audio_gain_db=float(item.get("audio_gain_db", 0.0)),
            audio_source_path=str(item.get("audio_source_path") or "") or None,
            audio_source_start_ms=int(item["audio_source_start_ms"]) if item.get("audio_source_start_ms") is not None else None,
            micro_zoom=bool(item.get("micro_zoom", False)),
            overlays=list(item.get("overlays") or []),
        ))
        cur_frame = end_frame
    tl = Timeline(fps=fps_frac, width=width, height=height, total_frames=cur_frame, clips=clips)
    tl.validate()
    return tl
