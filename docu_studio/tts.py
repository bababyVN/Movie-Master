"""Sample-exact narration synthesis: generates voice.wav and 0ms-drift script.srt together."""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

from .srt_aligner import detect_section_header

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _format_srt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, rem = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def probe_audio_duration_ms(audio_path: str | Path) -> int:
    """Measure exact duration in milliseconds for WAV or any audio file via ffprobe."""
    p = Path(audio_path)
    if not p.is_file():
        return 0
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                return int(round(wf.getnframes() * 1000 / wf.getframerate()))
        except Exception:
            pass
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        try:
            return int(round(float(res.stdout.strip()) * 1000))
        except ValueError:
            pass
    return 0


def split_script_lines(script_text: str) -> list[str]:
    """Split a narration script into clean sentence/cue lines without losing section headers."""
    lines: list[str] = []
    for raw_para in script_text.strip().splitlines():
        para = raw_para.strip()
        if not para:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            s = sent.strip()
            if s:
                lines.append(s)
    return lines


def _trim_silence_pcm(pcm_bytes: bytes, sampwidth: int = 2, threshold: int = 180) -> bytes:
    """Trim leading/trailing near-silence from 16-bit mono PCM while leaving tiny 40ms breath margin."""
    if sampwidth != 2 or not pcm_bytes:
        return pcm_bytes
    n = len(pcm_bytes) // 2
    samples = struct.unpack(f"<{n}h", pcm_bytes)
    first = next((i for i, v in enumerate(samples) if abs(v) > threshold), 0)
    last = next((i for i in range(n - 1, -1, -1) if abs(samples[i]) > threshold), n - 1)
    margin = 880  # ~40ms at 22050Hz
    first = max(0, first - margin)
    last = min(n - 1, last + margin)
    if last <= first:
        return pcm_bytes
    return pcm_bytes[first * 2:(last + 1) * 2]


def synthesize_synced_windows(
    lines: list[str],
    out_wav: str | Path,
    out_srt: str | Path,
    *,
    rate: int = 0,
    sentence_gap_ms: int = 380,
    section_gap_ms: int = 750,
    tail_pad_ms: int = 500,
) -> tuple[Path, Path, int]:
    """Synthesize each line separately with Windows SpeechSynthesizer and stitch with exact SRT timestamps."""
    if not lines:
        raise ValueError("lines must not be empty")
    wav_path = Path(out_wav)
    srt_path = Path(out_srt)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="docu_tts_") as tmp:
        tmp_dir = Path(tmp)
        manifest = tmp_dir / "lines.json"
        import json
        manifest.write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
        ps_script = tmp_dir / "synth.ps1"
        ps_script.write_text(
            f"""
Add-Type -AssemblyName System.Speech
$lines = Get-Content -Raw -Encoding UTF8 '{str(manifest)}' | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = {int(rate)}
for ($i = 0; $i -lt $lines.Count; $i++) {{
    $outFile = Join-Path '{str(tmp_dir)}' ("line_" + $i.ToString("0000") + ".wav")
    $synth.SetOutputToWaveFile($outFile)
    $synth.Speak($lines[$i])
}}
$synth.Dispose()
""",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Windows TTS failed: {res.stderr[-300:]}")

        # Concatenate WAV clips with exact measured pauses and build 0ms-drift SRT
        combined_pcm = bytearray()
        srt_blocks: list[str] = []
        cursor_ms = 0
        sr = 22050
        ch = 1
        sw = 2

        for idx, line_text in enumerate(lines):
            seg_wav = tmp_dir / f"line_{idx:04d}.wav"
            with wave.open(str(seg_wav), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw_pcm = wf.readframes(wf.getnframes())

            trimmed = _trim_silence_pcm(raw_pcm, sampwidth=sw)
            if idx > 0:
                is_sec = detect_section_header(line_text) is not None
                gap_ms = section_gap_ms if is_sec else sentence_gap_ms
                gap_frames = int(round(sr * gap_ms / 1000.0))
                combined_pcm.extend(b"\x00" * (gap_frames * ch * sw))
                cursor_ms += gap_ms

            n_frames = len(trimmed) // (ch * sw)
            dur_ms = int(round(n_frames * 1000.0 / sr))
            start_ms = cursor_ms
            end_ms = start_ms + dur_ms
            combined_pcm.extend(trimmed)
            cursor_ms = end_ms

            srt_blocks.append(
                f"{idx + 1}\n{_format_srt_ts(start_ms)} --> {_format_srt_ts(end_ms)}\n{line_text}\n"
            )

        tail_frames = int(round(sr * tail_pad_ms / 1000.0))
        combined_pcm.extend(b"\x00" * (tail_frames * ch * sw))
        total_ms = cursor_ms + tail_pad_ms

        with wave.open(str(wav_path), "wb") as out_wf:
            out_wf.setnchannels(ch)
            out_wf.setsampwidth(sw)
            out_wf.setframerate(sr)
            out_wf.writeframes(bytes(combined_pcm))

        srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")
        return wav_path, srt_path, total_ms
