"""Verify all synthesized 20m dual OmniVoice WAVs with faster-whisper and store timestamps."""
from __future__ import annotations

import json
import wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

MAN_PATH = Path(r"F:\AME_caine_003\scripts_20m_fhd\narrator_20m_dual_manifest.json")
VER_PATH = Path(r"F:\AME_caine_003\scripts_20m_fhd\narrator_20m_whisper_verify.txt")


def _load_16k_f32(wav_path: str) -> np.ndarray:
    with wave.open(wav_path, "rb") as w:
        sr = w.getframerate()
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if sr != 16000:
        arr = resample_poly(arr, 16000, sr).astype(np.float32)
    return arr


def main() -> None:
    manifest = json.loads(MAN_PATH.read_text(encoding="utf-8"))
    wm = WhisperModel("base.en", device="cpu", compute_type="int8")
    ver_lines: list[str] = []
    for key, info in manifest.items():
        print(f"Transcribing {key}...", flush=True)
        audio_16k = _load_16k_f32(info["wav_path"])
        segs, _ = wm.transcribe(audio_16k, language="en", word_timestamps=True)
        seg_list = []
        full_txt = []
        for s in segs:
            txt = s.text.strip()
            full_txt.append(txt)
            seg_list.append({
                "start_s": round(float(s.start), 3),
                "end_s": round(float(s.end), 3),
                "text": txt,
            })
        info["whisper_text"] = " ".join(full_txt)
        info["whisper_segments"] = seg_list
        ver_lines.append(f"=== {key} ({info['duration_s']:.2f}s | {info['group']}) ===")
        ver_lines.append(f"SCRIPT : {info['text']}")
        ver_lines.append(f"WHISPER: {info['whisper_text']}\n")

    MAN_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    VER_PATH.write_text("\n".join(ver_lines), encoding="utf-8")
    print(f"Verified {len(manifest)} WAVs -> {VER_PATH}")


if __name__ == "__main__":
    main()
