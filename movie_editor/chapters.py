"""Detect chapter headings such as "Number 12, Rita Hayworth — ..." in the narration.

Speech-to-text (Whisper) writes headings in several ways, all handled here:
  "Number 12, Rita Hayworth — The Star Who ..."       heading at the start of a cue
  "12."  +  next cue "Rita Hayworth."                 bare number cue, name in the next cue
  "... never approved, number nine, Orson Welles, ..." heading in the middle of a cue
  "Number 7"  +  next cue "Katharine Hepburn, ..."     name in the next cue
A heading needs a capitalised name after the number (or a name in the next cue), so ordinary phrases like
"the number one box office star" are not chapters. Each number is used once (the first occurrence).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .srt import Cue

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_NUM = r"(\d{1,2}|" + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")"
DEFAULT_HEADING_RE = re.compile(r"^\s*(?:number|no\.|#)\s*" + _NUM + r"\b[\s,.:\-–—]*(.*)$", re.IGNORECASE)
_BARE_RE = re.compile(r"^\s*(\d{1,2})\s*[.):]\s*(.*)$")
_MID_RE = re.compile(r"[,.;:!?]\s+(?i:number)\s+((?i:" + _NUM[1:-1] + r"))\s*[,.:\-–—]\s*([A-Z].*)$")


@dataclass(frozen=True)
class Chapter:
    order: int
    number: int | None
    title: str
    start_ms: int

    @property
    def label(self) -> str:
        return f"ch{self.number if self.number is not None else self.order:02d}"


def _number(token: str) -> int | None:
    token = token.lower()
    return int(token) if token.isdigit() else _WORD_NUMBERS.get(token)


def _starts_with_name(text: str) -> bool:
    return bool(re.match(r"^[\"'“‘(]?[A-Z]", text.strip()))


def _find_heading(cues: list[Cue], i: int, heading_re: re.Pattern) -> tuple[int, str, int] | None:
    """(number, title, start_ms) when cue i holds a chapter heading."""
    cue = cues[i]
    nxt = cues[i + 1] if i + 1 < len(cues) else None
    candidates = []
    m = heading_re.match(cue.text)
    if m:
        candidates.append((m.group(1), m.group(2).strip(), cue.start_ms))
    m = _BARE_RE.match(cue.text)
    if m and not m.group(2).strip():  # a cue that is only "12."
        candidates.append((m.group(1), "", cue.start_ms))
    m = _MID_RE.search(cue.text)
    if m:
        # The chapter starts with this cue when the heading is in its first half, else with the next cue.
        early = m.start() < len(cue.text) / 2 or nxt is None
        candidates.append((m.group(1), m.group(2).strip(), cue.start_ms if early else nxt.start_ms))
    for token, rest, start in candidates:
        number = _number(token)
        if number is None or not 1 <= number <= 99:
            continue
        if len(rest.split()) < 2:  # "Number 7" / "12." / "Number one,": the name is in the next cue
            if rest and not _starts_with_name(rest):
                continue
            if nxt is None or not _starts_with_name(nxt.text):
                continue
            rest = f"{rest} {nxt.text}".strip()
        elif not _starts_with_name(rest):
            continue  # "number one box office star" is not a heading
        return number, rest, start
    return None


def detect_chapters(cues: list[Cue], heading_re: re.Pattern = DEFAULT_HEADING_RE) -> list[Chapter]:
    chapters: list[Chapter] = []
    seen: set[int] = set()
    for i in range(len(cues)):
        found = _find_heading(cues, i, heading_re)
        if not found or found[0] in seen:
            continue
        number, title, start = found
        if chapters and start <= chapters[-1].start_ms:
            continue
        seen.add(number)
        chapters.append(Chapter(len(chapters) + 1, number, title, start))
    if not chapters or chapters[0].start_ms > 0:
        intro = Chapter(0, 0, "Intro", 0)
        chapters.insert(0, intro)
    return chapters
