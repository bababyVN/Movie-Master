"""Read the script per chapter and list the sources it needs (films, newsreel events, photos).

The LLM step reuses the same modes as the visual plan (manual / web / API); answers are saved as
research_answer_*.json so a re-run never asks twice. Mode "none" gives a minimal list from the headings.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..chapters import Chapter
from ..srt import Cue

RESEARCH_PROMPT = """You are a research assistant for a YouTube documentary about classic Hollywood. Below is the narration of ONE chapter. List the footage and photos an editor should collect so that every part of the narration can be illustrated.

Rules:
1. "star": the main person of the chapter (full name), or "" for an intro/outro without one.
2. "people": every real person named in the narration who could appear on screen (actors, directors, executives, columnists).
3. "films": every film named in the narration, plus 2-5 other well-known films of the star from the period discussed that would give good footage of them. Use the exact English release title and the release year. "people": who of the listed people appears in it. "named": true if the narration names it.
4. "events": real events the narration describes (hearings, court cases, signings, premieres, ceremonies, press conferences). "newsreel_query": 2-5 keywords as a 1940s-1960s newsreel title would use them (e.g. "Hollywood Red probe"). "photo_query": what to search on Wikimedia Commons (e.g. "Hollywood Ten 1947").
5. "photo_queries": 3-8 searches for Wikimedia Commons: the star's name, other important people's names, and places/objects that are discussed (e.g. "Columbia Pictures studio 1940s").

Answer with JSON only, no commentary:
{"star": "", "people": [], "films": [{"title": "", "year": 1946, "people": [], "named": true}], "events": [{"what": "", "year": 1947, "newsreel_query": "", "photo_query": ""}], "photo_queries": []}"""


@dataclass
class FilmNeed:
    title: str
    year: int | None = None
    people: list[str] = field(default_factory=list)
    named: bool = False

    @property
    def label(self) -> str:
        return f"{self.title} ({self.year})" if self.year else self.title


@dataclass
class EventNeed:
    what: str
    year: int | None = None
    newsreel_query: str = ""
    photo_query: str = ""


@dataclass
class BeatNeed:
    beat_id: int
    chapter: str
    star: str
    persons: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    missing_films: list[str] = field(default_factory=list)
    archival: bool = False
    event_query: str = ""
    text: str = ""


@dataclass
class ChapterNeeds:
    label: str
    title: str
    number: int | None
    narration_ms: int
    star: str = ""
    people: list[str] = field(default_factory=list)
    films: list[FilmNeed] = field(default_factory=list)
    events: list[EventNeed] = field(default_factory=list)
    photo_queries: list[str] = field(default_factory=list)
    folder: str = ""  # sub-folder of the movies root that holds this chapter's sources
    beat_needs: list[BeatNeed] = field(default_factory=list)


def chapter_cues(cues: list[Cue], chapters: list[Chapter]) -> list[tuple[Chapter, list[Cue]]]:
    out = []
    for k, chapter in enumerate(chapters):
        end = chapters[k + 1].start_ms if k + 1 < len(chapters) else None
        chunk = [c for c in cues if c.start_ms >= chapter.start_ms and (end is None or c.start_ms < end)]
        if chunk:
            out.append((chapter, chunk))
    return out


def heading_person(chapter: Chapter) -> str:
    head = re.split(r"\s[—–-]\s|:|\.", chapter.title)[0].strip(" ,.")
    return head if chapter.number and head and len(head.split()) <= 4 and head[:1].isupper() else ""


def _int(value) -> int | None:
    try:
        year = int(str(value)[:4])
    except (TypeError, ValueError):
        return None
    return year if 1880 <= year <= 2100 else None


def _strings(values) -> list[str]:
    return [v.strip() for v in values or [] if isinstance(v, str) and v.strip()]


def parse_research(answer: str, needs: ChapterNeeds) -> ChapterNeeds:
    from ..script.visual_plan import _extract_json
    data = _extract_json(answer)
    needs.star = str(data.get("star") or needs.star or "").strip()
    needs.people = list(dict.fromkeys(([needs.star] if needs.star else []) + _strings(data.get("people"))))
    seen = set()
    for f in data.get("films") or []:
        if not isinstance(f, dict) or not str(f.get("title") or "").strip():
            continue
        film = FilmNeed(str(f["title"]).strip(), _int(f.get("year")), _strings(f.get("people")), bool(f.get("named")))
        if film.label.lower() not in seen:
            seen.add(film.label.lower())
            needs.films.append(film)
    for e in data.get("events") or []:
        if isinstance(e, dict) and str(e.get("what") or "").strip():
            needs.events.append(EventNeed(str(e["what"]).strip(), _int(e.get("year")),
                                          str(e.get("newsreel_query") or "").strip(), str(e.get("photo_query") or "").strip()))
    needs.photo_queries = list(dict.fromkeys(_strings(data.get("photo_queries")) or needs.people[:3]))
    return needs


def research_chapters(cues: list[Cue], chapters: list[Chapter], mode: str, work_dir: Path, client=None,
                      web_client=None, progress=print) -> tuple[list[ChapterNeeds], list[Path], list[str]]:
    """Returns (needs per chapter, prompt files still waiting for a pasted answer, warnings)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    result: list[ChapterNeeds] = []
    pending: list[Path] = []
    warnings: list[str] = []
    web_failed = False
    groups = chapter_cues(cues, chapters)
    for n, (chapter, chunk) in enumerate(groups, 1):
        needs = ChapterNeeds(chapter.label, chapter.title, chapter.number, chunk[-1].end_ms - chunk[0].start_ms,
                             heading_person(chapter))
        needs.people = [needs.star] if needs.star else []
        needs.photo_queries = list(needs.people)
        result.append(needs)
        if mode == "none":
            continue
        user = f"CHAPTER: {chapter.title}\n\nNARRATION:\n" + "\n".join(c.text for c in chunk)
        name = f"{n:02d}_{chapter.label}"
        if mode in ("manual", "web"):
            prompt_path = work_dir / f"research_prompt_{name}.txt"
            answer_path = work_dir / f"research_answer_{name}.json"
            prompt_text = RESEARCH_PROMPT + "\n\n" + user + "\n"
            prompt_path.write_text(prompt_text, encoding="utf-8")
            has_answer = answer_path.exists() and answer_path.read_text(encoding="utf-8").strip()
            if not has_answer and mode == "web" and web_client is not None and not web_failed:
                try:
                    progress(f"web: sending {prompt_path.name} ({n}/{len(groups)})")
                    answer_path.write_text(web_client.ask(prompt_text), encoding="utf-8")
                    has_answer = True
                except Exception as exc:  # the rest falls back to pasting by hand
                    web_failed = True
                    warnings.append(f"web chat stopped at {prompt_path.name}: {exc}")
            if not has_answer:
                answer_path.touch()
                pending.append(prompt_path)
                continue
            answer = answer_path.read_text(encoding="utf-8")
        else:
            answer = client.complete(RESEARCH_PROMPT, user)
        try:
            parse_research(answer, needs)
        except (ValueError, json.JSONDecodeError) as exc:
            warnings.append(f"{name}: could not read the AI answer ({exc}); only the heading is used")
    return result, pending, warnings


def save_needs(needs: list[ChapterNeeds], path: Path) -> None:
    path.write_text(json.dumps([asdict(n) for n in needs], indent=1, ensure_ascii=False), encoding="utf-8")


def load_needs(path: Path) -> list[ChapterNeeds]:
    out = []
    for row in json.loads(path.read_text(encoding="utf-8-sig")):  # -sig: files saved by Notepad
        row["films"] = [FilmNeed(**f) for f in row.get("films", [])]
        row["events"] = [EventNeed(**e) for e in row.get("events", [])]
        row["beat_needs"] = [BeatNeed(**b) for b in row.get("beat_needs", [])]
        allowed = ChapterNeeds.__dataclass_fields__.keys()
        out.append(ChapterNeeds(**{k: v for k, v in row.items() if k in allowed}))
    return out


_EVENT_STOP = frozenset({
    "about", "after", "before", "being", "between", "could", "during", "first", "found",
    "would", "their", "there", "these", "those", "which", "while", "where", "years", "later",
})


def _concise_query(text: str, limit: int = 5) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9]{4,}", text) if w.lower() not in _EVENT_STOP]
    return " ".join(words[:limit])


def needs_from_visual_plan(plan_path: Path, timeline_path: Path | None = None) -> tuple[list[ChapterNeeds], list[BeatNeed]]:
    """Build chapter & beat-targeted source needs directly from visual_plan.json (and optional timeline.json)."""
    from ..library.db import parse_title_year
    from ..script.visual_plan import load_plan

    p = Path(plan_path)
    if p.is_dir():
        p = p / "visual_plan.json"
    beats = load_plan(p)
    tl_file = timeline_path or (p.parent / "timeline.json")
    weak_beats: set[int] = set()
    if tl_file.is_file():
        try:
            tl_data = json.loads(tl_file.read_text(encoding="utf-8"))
            for c in tl_data.get("clips", []):
                bid = c.get("beat_id")
                if bid is not None and (c.get("confidence") in ("low", "missing") or (c.get("match_score") or 0.0) < 0.45):
                    weak_beats.add(int(bid))
        except Exception:
            pass

    by_ch: dict[str, list] = {}
    for b in beats:
        by_ch.setdefault(b.chapter, []).append(b)

    chapters_out: list[ChapterNeeds] = []
    all_beat_needs: list[BeatNeed] = []
    for ch_label, ch_beats in by_ch.items():
        m_num = re.match(r"ch(\d+)", ch_label, re.IGNORECASE)
        ch_num = int(m_num.group(1)) if m_num and int(m_num.group(1)) > 0 else None
        narr_ms = sum(max(0, b.end_ms - b.start_ms) for b in ch_beats)
        person_counts: dict[str, int] = {}
        for b in ch_beats:
            for person in b.persons:
                person_counts[person] = person_counts.get(person, 0) + 1
        star = max(person_counts, key=person_counts.get) if person_counts else ""
        people = sorted(person_counts, key=person_counts.get, reverse=True)
        seen_films: set[str] = set()
        films: list[FilmNeed] = []
        events: list[EventNeed] = []
        beat_needs: list[BeatNeed] = []
        photo_q: list[str] = list(people[:4])

        for b in ch_beats:
            for fname in [*b.mentioned_missing_films, *b.films]:
                title, yr = parse_title_year(fname)
                lbl = f"{title} ({yr})" if yr else title
                if lbl.lower() not in seen_films and len(title) >= 3:
                    seen_films.add(lbl.lower())
                    films.append(FilmNeed(title, yr, list(b.persons or ([star] if star else [])), named=True))
            is_weak = (not weak_beats) or (b.beat_id in weak_beats)
            if b.archival:
                ym = re.search(r"\b(19\d\d|20\d\d)\b", b.text)
                yr = int(ym.group(1)) if ym else None
                nq = _concise_query(b.text, 4)
                pq = f"{star} {nq}".strip() if star else nq
                events.append(EventNeed(b.text[:100], yr, nq, pq))
                if pq:
                    photo_q.append(pq)
            if b.archival or b.mentioned_missing_films or is_weak:
                bn = BeatNeed(
                    beat_id=b.beat_id,
                    chapter=ch_label,
                    star=star,
                    persons=list(b.persons),
                    queries=list(b.queries[:2]),
                    missing_films=list(b.mentioned_missing_films),
                    archival=b.archival,
                    event_query=_concise_query(b.text, 5),
                    text=b.text[:180],
                )
                beat_needs.append(bn)
                all_beat_needs.append(bn)

        cn = ChapterNeeds(
            label=ch_label,
            title=f"{star} ({ch_label})" if star else ch_label,
            number=ch_num,
            narration_ms=narr_ms,
            star=star,
            people=people,
            films=films,
            events=events,
            photo_queries=list(dict.fromkeys(q for q in photo_q if q)),
            beat_needs=beat_needs,
        )
        chapters_out.append(cn)
    return chapters_out, all_beat_needs
