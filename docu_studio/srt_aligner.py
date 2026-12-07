"""SRT parser and story-first beat segmentation (3.5-7.0s coherent beats)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .schema import StoryBeat

_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_SECTION_RE = re.compile(
    r"\bnumber\s+(one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|\d+)\b"
    r"(?:[:,.\s—–-]+([^\n.?!]{3,60}))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SrtCue:
    index: int
    start_ms: int
    end_ms: int
    text: str

    @property
    def ends_sentence(self) -> bool:
        stripped = self.text.rstrip(" \"')]}»”’")
        return bool(stripped) and stripped.endswith((".", "!", "?"))


def _parse_ts(match: re.Match[str]) -> int:
    h, m, s, ms = (int(g) for g in match.groups())
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def parse_srt(path: str | Path) -> list[SrtCue]:
    """Parse an SRT file into clean SrtCue objects."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    cues: list[SrtCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 0
        if "-->" not in lines[0] and len(lines) >= 2 and "-->" in lines[1]:
            ts_idx = 1
        elif "-->" not in lines[0]:
            continue
        times = _TIME_RE.findall(lines[ts_idx])
        if len(times) < 2:
            continue
        start_ms = _parse_ts(_TIME_RE.search(lines[ts_idx].split("-->")[0]))  # type: ignore[arg-type]
        end_ms = _parse_ts(_TIME_RE.search(lines[ts_idx].split("-->")[1]))  # type: ignore[arg-type]
        text = re.sub(r"<[^>]+>", "", " ".join(lines[ts_idx + 1:])).strip()
        if text and end_ms > start_ms:
            cues.append(SrtCue(index=len(cues) + 1, start_ms=start_ms, end_ms=end_ms, text=text))
    return cues


def detect_section_header(text: str) -> tuple[int, str] | None:
    """Detect spoken section transitions like 'Number one, the conversation...'."""
    m = _SECTION_RE.search(text)
    if not m:
        return None
    raw_num = m.group(1).lower()
    num = int(raw_num) if raw_num.isdigit() else _WORD_NUMBERS.get(raw_num)
    if num is None:
        return None
    title = (m.group(2) or "").strip(" ,.:;—–-")
    if title and title.islower():
        title = title.title()
    return num, title


def cues_to_beats(
    cues: list[SrtCue],
    *,
    total_duration_ms: int | None = None,
    target_ms: int = 4500,
    min_ms: int = 3000,
    max_ms: int = 7000,
) -> list[StoryBeat]:
    """Group SRT cues into contiguous story beats (3-7s) aligned to sentence ends & section starts."""
    if not cues:
        return []

    beats: list[StoryBeat] = []
    group: list[SrtCue] = []
    current_section: int | None = None
    current_title: str = ""
    pending_section_start = False

    def flush(next_start_ms: int | None) -> None:
        nonlocal pending_section_start
        if not group:
            return
        start_ms = 0 if not beats else beats[-1].end_ms
        end_ms = next_start_ms if next_start_ms is not None else group[-1].end_ms
        if end_ms <= start_ms:
            end_ms = max(start_ms + 500, group[-1].end_ms)
        narration = " ".join(c.text for c in group).strip()
        is_hook = current_section is None
        beats.append(
            StoryBeat(
                beat_id=len(beats) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                narration=narration,
                section_number=current_section,
                section_title=current_title,
                is_hook=is_hook,
                is_section_start=pending_section_start,
            )
        )
        pending_section_start = False
        group.clear()

    for i, cue in enumerate(cues):
        sec = detect_section_header(cue.text)
        # Only treat as a new section if it increases monotonically (avoids dialogue mentioning "number one")
        is_new_section = sec is not None and (current_section is None or sec[0] == current_section + 1)
        if is_new_section and group:
            flush(cue.start_ms)
        if is_new_section and sec is not None:
            current_section, current_title = sec
            pending_section_start = True

        group.append(cue)
        span_start = 0 if not beats else beats[-1].end_ms
        dur = cue.end_ms - span_start
        next_cue = cues[i + 1] if i + 1 < len(cues) else None
        next_sec = detect_section_header(next_cue.text) if next_cue else None
        next_is_section = next_sec is not None and (current_section is None or next_sec[0] == current_section + 1)

        should_cut = (
            next_cue is None
            or next_is_section
            or (dur >= target_ms and cue.ends_sentence)
            or dur >= max_ms
            or (dur >= min_ms and next_cue.start_ms - cue.end_ms >= 350)
        )
        if should_cut:
            midpoint = (cue.end_ms + next_cue.start_ms) // 2 if next_cue and next_cue.start_ms > cue.end_ms else (
                next_cue.start_ms if next_cue else cue.end_ms
            )
            flush(midpoint if next_cue else None)

    if total_duration_ms is not None and beats and total_duration_ms > beats[-1].end_ms:
        beats[-1].end_ms = total_duration_ms

    # Mark title card right before Section 1 if a hook exists
    for idx, beat in enumerate(beats):
        if beat.is_section_start and beat.section_number == 1 and idx > 0:
            beats[idx - 1].is_title_card = True
            break
    return beats
