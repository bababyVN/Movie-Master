"""Demo helper: synthesize a narration with Windows TTS, build voice.wav + an exactly aligned SRT.

  python scripts/demo_tts.py text.txt OUT_DIR [rate -10..10] [pause seconds]
"""
import re
import subprocess
import sys
import wave
from pathlib import Path

from movie_editor.srt import Cue, write_srt

text_path, out = Path(sys.argv[1]), Path(sys.argv[2])
speech_rate = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # SAPI -10..10
pause_s = float(sys.argv[4]) if len(sys.argv) > 4 else 0.35
out.mkdir(parents=True, exist_ok=True)
parts = out / "tts_parts"
parts.mkdir(exist_ok=True)
sentences = [s.strip() for p in re.split(r"\n\s*\n", text_path.read_text(encoding="utf-8"))
             for s in re.split(r"(?<=[.!?])\s+", p.replace("\n", " ")) if s.strip()]

ps_lines = ["Add-Type -AssemblyName System.Speech", "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
            f"$s.Rate = {speech_rate}",
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(48000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)"]
for i, sentence in enumerate(sentences):
    target = parts / f"s{i:03d}.wav"
    safe = sentence.replace("'", "''")
    ps_lines += [f"$s.SetOutputToWaveFile('{target}', $fmt)", f"$s.Speak('{safe}')"]
ps_lines.append("$s.Dispose()")
script = parts / "tts.ps1"
script.write_text("\n".join(ps_lines), encoding="utf-8-sig")
subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)], check=True)

rate = 48000
pause = int(pause_s * rate)
frames = bytearray()
cues = []
t = int(0.4 * rate)
frames += b"\x00\x00" * t
for i, sentence in enumerate(sentences):
    with wave.open(str(parts / f"s{i:03d}.wav")) as w:
        data = w.readframes(w.getnframes())
    n = len(data) // 2
    cues.append(Cue(i + 1, t * 1000 // rate, (t + n) * 1000 // rate, sentence))
    frames += data + b"\x00\x00" * pause
    t += n + pause
with wave.open(str(out / "voice.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(bytes(frames))
(out / "script.srt").write_text(write_srt(cues), encoding="utf-8")
print(f"{len(cues)} sentences, {t / rate:.2f}s -> {out / 'voice.wav'}, {out / 'script.srt'}")
