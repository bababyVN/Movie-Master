import json
import re
import sys
import wave
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Admin\Desktop\Apps\RevoVoice Studio Pro\resources\app")
sys.path.insert(0, r"F:\ai_movie_editor")
from omnivoice import OmniVoice
from movie_editor.memorial import parse_memorial_script, detect_speech_spans

MODEL_DIR = r"C:\Users\Admin\AppData\Roaming\revovoice-desktop-studio\models\omnivoice"
ANCHOR_WAV = Path(r"F:\AME_caine_003\demo\sources\omni_sys_narr1.wav")
ANCHOR_TEXT = (
    "For generations of moviegoers, Sir Michael Caine was more than a legendary actor. "
    "Before Batman Begins, Christopher Nolan drove to Caine's house on a Sunday morning with the script, "
    "and Caine shaped Alfred's voice after an army sergeant he once served under."
)

PARTS = [
    "part_00_hook",
    "part_01_batman",
    "part_02_interstellar",
    "part_03_inception",
    "part_04_prestige",
    "part_05_tenet",
    "part_06_ending",
]


def split_chunks(text: str, max_words: int = 42) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_words = 0
    for s in sentences:
        w = len(s.split())
        if cur and cur_words + w > max_words:
            chunks.append(" ".join(cur))
            cur = [s]
            cur_words = w
        else:
            cur.append(s)
            cur_words += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def save_pcm16(path: Path, samples: np.ndarray, sr: int = 24000) -> None:
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak > 0.92:
        arr = arr * (0.90 / peak)
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def trim_chunk_edges(samples: np.ndarray, sr: int = 24000) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    abs_a = np.abs(arr)
    win = int(0.02 * sr)
    thresh = 0.008
    if len(arr) <= win:
        return arr
    # Find first and last active sample
    idx = np.where(abs_a > thresh)[0]
    if len(idx) == 0:
        return arr
    start = max(0, int(idx[0]) - int(0.04 * sr))
    end = min(len(arr), int(idx[-1]) + int(0.08 * sr))
    out = arr[start:end].copy()
    # Gentle 10ms fade edges
    fade = min(int(0.01 * sr), len(out) // 4)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade)
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    return out


def main():
    print("Loading OmniVoice on cuda:0 (float16)...", flush=True)
    model = OmniVoice.from_pretrained(MODEL_DIR, device_map="cuda:0", dtype=torch.float16)
    sr = int(getattr(model, "sampling_rate", 24000))
    print(f"Loaded OmniVoice sr={sr}", flush=True)

    manifest = {}
    base = Path(r"F:\AME_caine_003\parts")
    for pid in PARTS:
        pdir = base / pid
        raw = (pdir / "script_master.md").read_text(encoding="utf-8")
        parsed = parse_memorial_script(raw)
        nar_dir = pdir / "narrator_wavs"
        nar_dir.mkdir(parents=True, exist_ok=True)
        part_entries = []
        narr_idx = 0
        for blk_idx, blk in enumerate(parsed.segments):
            if not blk.is_narrator:
                continue
            narr_idx += 1
            text = blk.text.strip()
            chunks = split_chunks(text, max_words=40)
            pieces = []
            for ci, ch in enumerate(chunks):
                print(f"[{pid} narr_{narr_idx:02d}.{ci+1}/{len(chunks)}] {ch[:65]}...", flush=True)
                wav_list = model.generate(
                    text=ch,
                    language="en",
                    ref_audio=str(ANCHOR_WAV),
                    ref_text=ANCHOR_TEXT,
                    speed=0.98,
                )
                w = trim_chunk_edges(wav_list[0], sr=sr)
                pieces.append(w)
                if ci < len(chunks) - 1:
                    pieces.append(np.zeros(int(0.32 * sr), dtype=np.float32))
            full_arr = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            # Add tiny studio margin (0.10s head, 0.22s tail)
            full_arr = np.concatenate([
                np.zeros(int(0.10 * sr), dtype=np.float32),
                full_arr,
                np.zeros(int(0.22 * sr), dtype=np.float32),
            ])
            out_wav = nar_dir / f"narr_{narr_idx:02d}.wav"
            save_pcm16(out_wav, full_arr, sr=sr)
            spans = detect_speech_spans(out_wav)
            dur_s = len(full_arr) / sr
            part_entries.append({
                "narr_idx": narr_idx,
                "block_idx": blk_idx,
                "wav_path": str(out_wav),
                "duration_s": round(dur_s, 3),
                "speech_spans_ms": spans,
                "text": text,
            })
            print(f"  -> saved {out_wav.name} ({dur_s:.2f}s, {len(spans)} spans)", flush=True)
        manifest[pid] = part_entries
        (nar_dir / "narrator_manifest.json").write_text(
            json.dumps(part_entries, indent=2), encoding="utf-8"
        )
    Path(r"F:\AME_caine_003\narrator_all_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("ALL 7 PARTS NARRATOR SYNTHESIS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
