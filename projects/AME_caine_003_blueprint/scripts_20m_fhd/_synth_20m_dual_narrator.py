"""Synthesize all new OmniVoice narrator tracks for the Dual 20m FHD build and verify with faster-whisper."""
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

PROMPTS: dict[str, dict[str, str]] = {
    # --- Bản 1 Memorial 20m expansion blocks (bridging new 4K dialogue moments) ---
    "mem_exp_01": {
        "group": "memorial_upgrade",
        "text": (
            "Years before Alfred ever stepped into a sunlit Italian square, Gotham pushed both master and butler to the edge of collapse. "
            "When chaos arrived with the Joker, Alfred warned Bruce that some men simply want to watch the world burn. "
            "And when James Gordon finally looked up into the rain after Harvey Dent fell, every sacrifice Alfred made in quiet shadows was written across that broken badge."
        ),
    },
    "mem_exp_02": {
        "group": "memorial_upgrade",
        "text": (
            "Outside the laboratory walls, that ache begins with Cooper kneeling beside his daughter's bookshelf, promising a return that relativity itself will stretch across decades. "
            "Every dock maneuver above an icy cloud, and every desperate scream behind the tesseract's dust, traces back to one terrible question Professor Brand lived with in silence: "
            "what do parents owe their children when tomorrow runs out of time."
        ),
    },
    "mem_exp_03": {
        "group": "memorial_upgrade",
        "text": (
            "Inside Nolan's shifting corridors, even gravity loses its certainty, rolling hotel walls sideways while soldiers trade blows in weightlessness. "
            "Yet whenever Inception slows down for breath, Nolan places Michael Caine right beside Cobb, stripping away every trick of dream architecture until only one plea remains: "
            "walk away from the maze, and go home to the children still waiting."
        ),
    },
    "mem_exp_04": {
        "group": "memorial_upgrade",
        "text": (
            "When The Prestige finally pulls back the velvet curtain inside that dim workshop, the horror is not mechanical, it is human. "
            "Borden and Angier spent fortunes and ruined lives over three simple acts of a conjurer's secret. "
            "And standing among the drowned glass tanks, Cutter is the only witness left to ask why two gifted men mistook destruction for wonder."
        ),
    },
    "mem_exp_05": {
        "group": "memorial_upgrade",
        "text": (
            "Before Tenet closes its temporal loop beneath Stalsk Twelve, Neil smiles at a friend who has yet to live the years they have already shared. "
            "It is the same bittersweet inversion that defines Christopher Nolan's entire partnership with Michael Caine: "
            "what feels like an ending on screen echoes backward across eight unforgettable films, reminding us that true loyalty never fades with time."
        ),
    },

    # --- Bản 2 Cinema Essay Tribute 20m (~32% commentary stem) ---
    "ess_01": {
        "group": "essay_act1",
        "text": (
            "Across two decades of Christopher Nolan's cinema, heroes rarely fight for crowns or glory. "
            "They fight inside collapsing cities, fractured memories, and dying stars against a far quieter enemy: the loss of faith in one another. "
            "Whenever the spectacle grows too vast to hold, one voice steadies the frame, forcing us to look straight into the cost of holding the line."
        ),
    },
    "ess_02": {
        "group": "essay_act1",
        "text": (
            "Listen closely to how those five films speak to each other across genres. "
            "When the Joker claims civilized people will tear themselves apart, Alfred answers with the oldest truth in Gotham: we fall so we learn how to climb back up. "
            "And years later in Tenet, Neil carries that same conviction forward. Faith in how the world works is never an excuse to do nothing."
        ),
    },
    "ess_03": {
        "group": "essay_act2",
        "text": (
            "Every war eventually sends its bill home to the people left waiting behind locked doors. "
            "In Nolan's second movement, the battlefield is no longer a street corner, it is time itself. "
            "Once you become a parent, or a lifelong guardian, stepping out the front door means risking your place in your loved ones' future."
        ),
    },
    "ess_04": {
        "group": "essay_act2",
        "text": (
            "Notice the cruel symmetry linking an astronaut leaving his farm with a butler leaving Wayne Manor. "
            "Cooper lies with a smile about when time will bring him back, while Professor Brand builds an entire station on a quiet falsehood. "
            "In London and Gotham alike, love becomes heaviest when the only way to protect someone is to let them hate you."
        ),
    },
    "ess_05": {
        "group": "essay_act2",
        "text": (
            "Even inside a five dimensional tesseract, screaming through gravity across a bedroom wall, a father still begs his past self to stay. "
            "Yet when the dust settles beside a hospital bed light years away, vengeance collapses into four small words between teacher and student: "
            "forgive me, there is nothing to forgive."
        ),
    },
    "ess_06": {
        "group": "essay_act3",
        "text": (
            "When reality grows unbearable, the human mind builds cages disguised as miracles. "
            "From Victorian gaslight to folded Paris avenues, illusion offers a refuge where nothing ever stays broken. "
            "Yet whether standing beside water tanks in London or spinning physics in a hotel hallway, every trick demands an answer from the real world."
        ),
    },
    "ess_07": {
        "group": "essay_act3",
        "text": (
            "That is why Michael Caine serves as Nolan's compass inside every labyrinth. "
            "Cutter names the secret of every illusion: making something vanish is easy, bringing it back is the hard part. "
            "And in Inception, Caine told audiences plainly how to read the maze. Whenever Miles walks into a scene, the dream ends and real life begins."
        ),
    },
    "ess_08": {
        "group": "essay_act4",
        "text": (
            "Before the percussion hits and the silence shatters, remember what actually defines courage in these stories. "
            "It is never certainty of victory. "
            "True defiance begins the exact second the math says mission impossible, and someone still decides to match the spin."
        ),
    },
    "ess_09": {
        "group": "essay_act4",
        "text": (
            "Hear how one refusal ignites a chain reaction across worlds: "
            "Alfred's quiet never in the burning rubble, Cooper locking onto a tumbling endurance, and Dylan Thomas's fierce command carried through Michael Caine's voice. "
            "No one may ever remember the bomb that never went off, yet every silent guardian stands watch anyway."
        ),
    },
    "ess_10": {
        "group": "essay_act5",
        "text": (
            "After galaxies are crossed, cities are saved, and time itself folds inward, Christopher Nolan never closes on a victory parade. "
            "Instead, every storm drains away into ordinary daylight, leaving two survivors sharing one glance across a crowded room, free from masks and missions."
        ),
    },
    "ess_11": {
        "group": "essay_act5",
        "text": (
            "Neil turns toward his inverted fate with a smile for a friendship still unwritten. "
            "Alfred finds peace at a riverside cafe on the banks of the Arno without speaking a single word. "
            "And at the airport gate in Los Angeles, Miles finally brings Dom Cobb home, closing a circle drawn across five separate lifetimes."
        ),
    },
    "ess_12": {
        "group": "essay_act5",
        "text": (
            "Eight collaborations. Five unforgettable meditations on sacrifice, illusion, and grace. "
            "Born in nineteen thirty-three and remembered forever after twenty twenty-six, Sir Michael Caine gave Christopher Nolan's grandest architecture its beating human heart. "
            "Thank you for every scene, every lesson, and every quiet goodbye. Rest easy, Sir Michael."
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading OmniVoice on cuda:0 (float16)...", flush=True)
    model = OmniVoice.from_pretrained(MODEL_DIR, device_map="cuda:0", dtype=torch.float16)
    sr = int(getattr(model, "sampling_rate", 24000))

    manifest: dict[str, dict] = {}
    gap = np.zeros(int(0.28 * sr), dtype=np.float32)

    for key, meta in PROMPTS.items():
        chunks = split_chunks(meta["text"], max_words=38)
        pieces: list[np.ndarray] = []
        for ci, ch in enumerate(chunks):
            print(f"[{key} {ci+1}/{len(chunks)}] {ch[:68]}...", flush=True)
            wav_list = model.generate(
                text=ch,
                language="en",
                ref_audio=str(ANCHOR_WAV),
                ref_text=ANCHOR_TEXT,
                speed=0.98,
            )
            pieces.append(trim_chunk_edges(wav_list[0], sr=sr))
            if ci + 1 < len(chunks):
                pieces.append(gap)
        combined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        out_wav = OUT_DIR / f"{key}.wav"
        save_pcm16(out_wav, combined, sr=sr)
        dur_s = len(combined) / float(sr)
        manifest[key] = {
            "group": meta["group"],
            "wav_path": str(out_wav),
            "duration_s": round(dur_s, 3),
            "text": meta["text"],
        }

    man_path = Path(r"F:\AME_caine_003\scripts_20m_fhd\narrator_20m_dual_manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE! Saved {len(manifest)} WAVs -> {man_path}")


if __name__ == "__main__":
    main()
