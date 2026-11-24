"""Synthetic narration / SRT generation for tests and dry runs (no real voice needed)."""
from __future__ import annotations

import random
import re

from .srt import Cue, write_srt

_WORDS = ("hollywood studio contract actress director film camera screen star audience court lawyer "
          "producer script premiere theater glamour scandal career silent sound era golden picture").split()


def text_to_cues(text: str, wpm: int = 150, max_words: int = 14, seed: int = 0) -> list[Cue]:
    rng = random.Random(seed)
    cues: list[Cue] = []
    t = rng.randint(150, 900)
    for paragraph in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph.replace("\n", " ")):
            words = sentence.split()
            if not words:
                continue
            chunks = [words[i:i + max_words] for i in range(0, len(words), max_words)]
            for j, chunk in enumerate(chunks):
                duration = max(400, int(len(chunk) * 60000 / wpm * rng.uniform(0.88, 1.12)))
                cues.append(Cue(len(cues) + 1, t, t + duration, " ".join(chunk)))
                t += duration + (rng.randint(180, 420) if j == len(chunks) - 1 else rng.randint(0, 60))
        t += rng.randint(400, 900)
    return cues


def text_to_srt(text: str, wpm: int = 150, seed: int = 0) -> str:
    return write_srt(text_to_cues(text, wpm=wpm, seed=seed))


def lorem_script(target_minutes: float, wpm: int = 150, chapters: int = 15, seed: int = 0) -> str:
    rng = random.Random(seed)
    total_words = int(target_minutes * wpm)
    per_chapter = total_words // chapters
    parts: list[str] = []
    for number in range(chapters, 0, -1):
        paragraphs = [f"Number {number}, Star {number} — The Story Of Chapter {number}."]
        words = 0
        while words < per_chapter:
            sentences = []
            for _ in range(rng.randint(1, 4)):
                n = rng.randint(4, 26)
                words += n
                sentences.append(" ".join(rng.choice(_WORDS) for _ in range(n)).capitalize() + ".")
            paragraphs.append(" ".join(sentences))
        parts.append("\n\n".join(paragraphs))
    return "\n\n".join(parts)
