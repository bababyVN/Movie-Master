"""SRT parsing and validation. Timestamps are kept exactly as written."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_TS = r"(\d+):([0-5]?\d):([0-5]?\d)(?:[,.](\d{1,3}))?"
_CUE_TIME_RE = re.compile(rf"^\s*{_TS}\s*-->\s*{_TS}")
_SENTENCE_END_RE = re.compile(r"[.!?…][\"'”’)\]]*\s*$")


def _to_ms(hours: str, minutes: str, seconds: str, frac: str | None) -> int:
    millis = int(frac.ljust(3, "0")) if frac else 0
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + millis


@dataclass(frozen=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    text: str

    @property
    def is_valid(self) -> bool:
        return self.end_ms > self.start_ms

    @property
    def ends_sentence(self) -> bool:
        return bool(_SENTENCE_END_RE.search(self.text))


@dataclass(frozen=True)
class SrtIssue:
    kind: str  # invalid | empty | order | overlap | gap
    cue_index: int
    message: str


@dataclass
class SrtDocument:
    cues: list[Cue]
    issues: list[SrtIssue] = field(default_factory=list)

    @property
    def valid_cues(self) -> list[Cue]:
        return [c for c in self.cues if c.is_valid]

    @property
    def end_ms(self) -> int:
        return max((c.end_ms for c in self.valid_cues), default=0)


def parse_srt(text: str, gap_report_ms: int = 1500) -> SrtDocument:
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    cues: list[Cue] = []
    i, n = 0, len(lines)
    while i < n:
        match = _CUE_TIME_RE.match(lines[i])
        if not match:
            i += 1
            continue
        start = _to_ms(*match.group(1, 2, 3, 4))
        end = _to_ms(*match.group(5, 6, 7, 8))
        i += 1
        body: list[str] = []
        while i < n and lines[i].strip() and not _CUE_TIME_RE.match(lines[i]):
            body.append(lines[i].strip())
            i += 1
        # Missing blank line: the next cue's index number got swallowed into this body.
        if body and body[-1].isdigit() and i < n and _CUE_TIME_RE.match(lines[i]):
            body.pop()
        cues.append(Cue(len(cues) + 1, start, end, " ".join(body)))
    return SrtDocument(cues, validate_cues(cues, gap_report_ms))


def validate_cues(cues: list[Cue], gap_report_ms: int = 1500) -> list[SrtIssue]:
    issues: list[SrtIssue] = []
    prev: Cue | None = None
    for cue in cues:
        if not cue.is_valid:
            issues.append(SrtIssue("invalid", cue.index, f"end {cue.end_ms} <= start {cue.start_ms}"))
            continue
        if not cue.text:
            issues.append(SrtIssue("empty", cue.index, "cue has no text"))
        if prev is not None:
            if cue.start_ms < prev.start_ms:
                issues.append(SrtIssue("order", cue.index, f"starts before cue {prev.index}"))
            elif cue.start_ms < prev.end_ms:
                issues.append(SrtIssue("overlap", cue.index, f"overlaps cue {prev.index} by {prev.end_ms - cue.start_ms} ms"))
            elif cue.start_ms - prev.end_ms >= gap_report_ms:
                issues.append(SrtIssue("gap", cue.index, f"{cue.start_ms - prev.end_ms} ms gap after cue {prev.index}"))
        prev = cue
    return issues


def load_srt(path: str | Path, gap_report_ms: int = 1500) -> SrtDocument:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return parse_srt(text, gap_report_ms)


def write_srt(cues: list[Cue]) -> str:
    def fmt(ms: int) -> str:
        h, rest = divmod(ms, 3_600_000)
        m, rest = divmod(rest, 60_000)
        s, millis = divmod(rest, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"

    blocks = [f"{i}\n{fmt(c.start_ms)} --> {fmt(c.end_ms)}\n{c.text}\n" for i, c in enumerate(cues, 1)]
    return "\n".join(blocks)
