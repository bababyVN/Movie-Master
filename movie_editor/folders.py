"""Folder-based chapter locks.

    films/
        07 - Bette Davis/      -> footage for chapter "Number 7, Bette Davis ..."
        _shared/               -> generic footage (newsreels, studios); usable anywhere without penalty
        Some Film (1950).mkv   -> top-level files: no folder, usable anywhere (with the usual scoring)

A chapter is linked to a folder by the person name in the folder (matched against the chapter heading),
falling back to the number. Inside a linked chapter, footage comes from that folder first; a beat that
names someone else who has their own folder (e.g. a recap "Mae West fought ...") uses that person's folder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .chapters import Chapter
from .script.visual_plan import Beat

_FOLDER_RE = re.compile(r"^\s*(\d{1,3})(?:\s*[-._)]+\s*|\s+|$)(.*)$")
_TEASER_RE = re.compile(
    r"\b(the next star|next actor|next actress|next performer|next on our list|next person|the next icon|coming up next)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FolderGroup:
    key: str  # folder name as on disk
    number: int | None
    name: str  # person part of the folder name, '' if only a number

    @property
    def shared(self) -> bool:
        return is_shared(self.key)


def is_shared(folder: str | None) -> bool:
    return bool(folder) and folder.startswith("_")


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def parse_folder(name: str) -> FolderGroup:
    match = _FOLDER_RE.match(name)
    if match and not is_shared(name):
        return FolderGroup(name, int(match.group(1)), match.group(2).strip(" -._"))
    return FolderGroup(name, None, "" if is_shared(name) else name.strip())


def source_folder(path: str | Path, roots: list[str | Path]) -> str | None:
    """First sub-folder of the movies root that contains the file; None for files directly in a root."""
    p = Path(path).resolve()
    for root in roots:
        r = Path(root).resolve()
        if r.is_dir() and p.is_relative_to(r):
            parts = p.relative_to(r).parts
            return parts[0] if len(parts) > 1 else None
    return None


def _contains(haystack: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {haystack} "


def chapter_folder(chapter: Chapter, groups: list[FolderGroup]) -> FolderGroup | None:
    title = _norm(chapter.title)
    named = [g for g in groups if not g.shared and g.name and _contains(title, _norm(g.name))]
    if named:
        return max(named, key=lambda g: len(g.name))
    if chapter.number:
        numbered = [g for g in groups if not g.shared and g.number == chapter.number]
        if len(numbered) == 1:
            return numbered[0]
    return None


def apply_folder_locks(beats: list[Beat], chapters: list[Chapter], groups: list[FolderGroup]) -> list[str]:
    """Set Beat.folders for every beat; return human-readable lines describing the links."""
    by_label = {c.label: c for c in chapters}
    homes = {c.label: chapter_folder(c, groups) for c in chapters}
    next_chapter_map = {chapters[i].label: chapters[i + 1] for i in range(len(chapters) - 1)}
    person_folder = {_norm(g.name): g.key for g in groups if not g.shared and g.name}
    for beat in beats:
        named = [person_folder[_norm(p)] for p in beat.persons if _norm(p) in person_folder]
        home = homes.get(beat.chapter)
        beat.folders = list(dict.fromkeys(named)) or ([home.key] if home else [])

    # Unlock chapter-end teaser beats that introduce the upcoming chapter's star.
    beats_by_ch: dict[str, list[Beat]] = {}
    for beat in beats:
        beats_by_ch.setdefault(beat.chapter, []).append(beat)
    for ch_label, ch_beats in beats_by_ch.items():
        next_ch = next_chapter_map.get(ch_label)
        next_home = homes.get(next_ch.label) if next_ch else None
        if next_home is None:
            continue
        home = homes.get(ch_label)
        home_person_norm = _norm(home.name) if home and home.name else ""
        tail_start = max(0, len(ch_beats) - 2)
        teaser_started = False
        for idx, beat in enumerate(ch_beats):
            in_tail = idx >= tail_start
            if beat.transition_to_next or (in_tail and _TEASER_RE.search(beat.text)):
                teaser_started = True
            if (beat.transition_to_next or (in_tail and teaser_started)) and (
                not home_person_norm or not _contains(_norm(beat.text), home_person_norm)
            ):
                beat.folders = [next_home.key]
                if home_person_norm:
                    beat.persons = [p for p in beat.persons if _norm(p) != home_person_norm]

    lines = []
    for label, chapter in by_label.items():
        if not any(b.chapter == label for b in beats):
            continue
        home = homes[label]
        target = f"folder '{home.key}'" if home else "no folder (all footage)"
        lines.append(f"{label} {chapter.title[:40]!r} -> {target}")
    used = {h.key for h in homes.values() if h}
    for g in groups:
        if not g.shared and g.key not in used and (g.name or g.number):
            lines.append(f"warning: folder '{g.key}' matches no chapter heading (used only when a beat names {g.name or 'its person'})")
    return lines
