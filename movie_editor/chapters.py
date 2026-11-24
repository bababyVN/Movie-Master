"""Detect chapter headings such as "Number 12, Rita Hayworth — ..." in the narration."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .srt import Cue

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
DEFAULT_HEADING_RE = re.compile(r"^\s*(?:number|no\.|#)\s*(\d+|" + "|".join(_WORD_NUMBERS) + r")\b[\s,.:\-–—]*(.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class Chapter:
    order: int
    number: int | None
    title: str
    start_ms: int

    @property
    def label(self) -> str:
        return f"ch{self.number if self.number is not None else self.order:02d}"


def detect_chapters(cues: list[Cue], heading_re: re.Pattern = DEFAULT_HEADING_RE) -> list[Chapter]:
    chapters: list[Chapter] = []
    for cue in cues:
        match = heading_re.match(cue.text)
        if not match:
            continue
        token = match.group(1).lower()
        number = int(token) if token.isdigit() else _WORD_NUMBERS.get(token)
        chapters.append(Chapter(len(chapters) + 1, number, match.group(2).strip() or cue.text, cue.start_ms))
    if not chapters or chapters[0].start_ms > 0:
        intro = Chapter(0, 0, "Intro", 0)
        chapters.insert(0, intro)
    return chapters
