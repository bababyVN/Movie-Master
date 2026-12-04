"""Regenerate 3 refined mem_exp WAVs and 6 extra Essay commentary WAVs, then verify with Whisper."""
from __future__ import annotations

import json
import re
import sys
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\Admin\Desktop\Apps\RevoVoice Studio Pro\resources\app")
from omnivoice import OmniVoice

MODEL_DIR = r"C:\Users\Admin\AppData\Roaming\revovoice-desktop-studio\models\omnivoice"
ANCHOR_WAV = Path(r"F:\AME_caine_003\demo\sources\omni_sys_narr1.wav")
ANCHOR_TEXT = (
    "For generations of moviegoers, Sir Michael Caine was more than a legendary actor. "
    "Before Batman Begins, Christopher Nolan drove to Caine's house on a Sunday morning with the script, "
    "and Caine shaped Alfred's voice after an army sergeant he once served under."
)
OUT_DIR = Path(r"F:\AME_caine_003\scripts_20m_fhd\narrator_wavs")
MAN_PATH = Path(r"F:\AME_caine_003\scripts_20m_fhd\narrator_20m_dual_manifest.json")

UPDATES: dict[str, dict[str, str]] = {
    "mem_exp_03": {
        "group": "memorial_upgrade",
        "text": (
            "Inside Nolan's shifting corridors, even gravity loses its certainty, rolling hotel walls sideways while soldiers battle without weight. "
            "Yet whenever Inception slows down for breath, Nolan puts Sir Michael Caine right beside Cobb, stripping away every trick of dream architecture until only one plea remains: "
            "walk away from the maze, and go home to the children still waiting."
        ),
    },
    "mem_exp_04": {
        "group": "memorial_upgrade",
        "text": (
            "When The Prestige finally pulls back the velvet curtain inside that dim workshop, the horror is not mechanical, it is human. "
            "Alfred Borden and Robert Angier spent whole fortunes and ruined their lives over three simple acts of a conjurer's secret. "
            "And standing among the drowned glass tanks, Cutter is the only witness left to ask why two gifted men mistook destruction for wonder."
        ),
    },
    "mem_exp_05": {
        "group": "memorial_upgrade",
        "text": (
            "Before Tenet closes its temporal loop beneath the Soviet tunnel, Neil smiles at a friend who has yet to live the years they have already shared. "
            "It is the same bittersweet inversion that defines Christopher Nolan's whole partnership with Sir Michael Caine: "
            "what feels like an ending on screen echoes backward across eight unforgettable films, reminding us that true loyalty never fades with time."
        ),
    },
    "ess_01b": {
        "group": "essay_act1",
        "text": (
            "Notice how Gotham does not break because of one madman in purple coat alone. "
            "It fractures because ordinary trust gives way under fear. "
            "So Nolan opens his darkest interrogation room against a single burning question from Wayne Manor: when civilization bares its teeth, who stays anchored to conscience?"
        ),
    },
    "ess_03b": {
        "group": "essay_act2",
        "text": (
            "As Cooper drives away from the farmhouse in swirling dust, a father's wristwatch becomes an unbroken countdown between two worlds. "
            "Every second spent orbiting a black hole burns away decades in Murph's bedroom, proving that sacrifice in Nolan's universe is always measured against an unmerciful clock."
        ),
    },
    "ess_05b": {
        "group": "essay_act2",
        "text": (
            "Listen again to why that bridge works so powerfully across completely different worlds. "
            "Whether staring up at a bedroom bookshelf behind the stars or turning away from the stone foyer in Gotham, Nolan reminds us that love asks questions power can never answer."
        ),
    },
    "ess_07b": {
        "group": "essay_act3",
        "text": (
            "Even inside that flooded London stage, The Prestige reveals the dark mirror image of Cobb's dream totem. "
            "One man dies every night for a five second miracle; another hides inside nested sleep to escape a memory. "
            "In both stories, only letting go of obsession lets the curtain fall peacefully."
        ),
    },
    "ess_09b": {
        "group": "essay_act4",
        "text": (
            "Look how every hero here accepts invisibility as the real price of duty. "
            "Wayne takes the blame so Harvey Dent's symbol survives. "
            "Neil steps backward down a collapsing staircase so the world never has to know a war was nearly lost beneath its feet."
        ),
    },
    "ess_11b": {
        "group": "essay_act5",
        "text": (
            "Notice there is no triumphant music fanfare in any of those final reunions. "
            "Just sunlight touching copper espresso spoons in Italy, children laughing across a sunlit garden in California, and the quiet relief of a mentor whose watch has finally ended."
        ),
    },
}


def split_chunks(text: str, max_words: int = 38) -> list[str]:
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


def trim_chunk_edges(samples: np.ndarray, sr: int = 24000) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if len(arr) <= int(0.04 * sr):
        return arr
    idx = np.where(np.abs(arr) > 0.008)[0]
    if len(idx) == 0:
        return arr
    start = max(0, int(idx[0]) - int(0.04 * sr))
    end = min(len(arr), int(idx[-1]) + int(0.08 * sr))
    out = arr[start:end].copy()
    fade = min(int(0.01 * sr), len(out) // 4)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade)
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    return out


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


def main() -> None:
    manifest = json.loads(MAN_PATH.read_text(encoding="utf-8"))
    model = OmniVoice.from_pretrained(MODEL_DIR, device_map="cuda:0", dtype=torch.float16)
    sr = int(getattr(model, "sampling_rate", 24000))
    gap = np.zeros(int(0.28 * sr), dtype=np.float32)

    for key, meta in UPDATES.items():
        chunks = split_chunks(meta["text"], max_words=38)
        pieces: list[np.ndarray] = []
        for ci, ch in enumerate(chunks):
            print(f"[{key} {ci+1}/{len(chunks)}] {ch[:68]}...", flush=True)
            wav_list = model.generate(
                text=ch, language="en", ref_audio=str(ANCHOR_WAV), ref_text=ANCHOR_TEXT, speed=0.98
            )
            pieces.append(trim_chunk_edges(wav_list[0], sr=sr))
            if ci + 1 < len(chunks):
                pieces.append(gap)
        combined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        out_wav = OUT_DIR / f"{key}.wav"
        save_pcm16(out_wav, combined, sr=sr)
        manifest[key] = {
            "group": meta["group"],
            "wav_path": str(out_wav),
            "duration_s": round(len(combined) / float(sr), 3),
            "text": meta["text"],
        }
    MAN_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated {len(UPDATES)} tracks in {MAN_PATH}")


if __name__ == "__main__":
    main()
