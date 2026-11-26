"""Turn the narration (SRT cues) into visual beats: who/what should be on screen.

Modes:
  none      heuristic plan, no LLM (offline, for tests and fallbacks)
  manual    writes prompt files; the user pastes them into any chat LLM and saves the answers
  web       like manual, but the prompts are sent to ChatGPT / Gemini / Claude in the browser automatically
  openrouter / openai / ollama   automatic via an OpenAI-compatible API (cached, spend-limited)
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..chapters import Chapter
from ..srt import Cue
from ..timebase import format_timestamp
from .llm_client import ChatClient

MAX_CUES_PER_PROMPT = 120


@dataclass
class FilmInfo:
    title: str
    year: int | None = None
    people: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.title} ({self.year})" if self.year else self.title


@dataclass
class Beat:
    beat_id: int
    chapter: str
    start_ms: int
    end_ms: int
    cue_first: int
    cue_last: int
    text: str
    persons: list[str] = field(default_factory=list)
    films: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    mood: str = ""
    shot: str = "any"
    archival: bool = False
    mentioned_missing_films: list[str] = field(default_factory=list)
    folders: list[str] = field(default_factory=list)  # footage folders locked to this beat (set at run time)
    visual_focus: str = "auto"  # person | scene | action | auto
    transition_to_next: bool = False


@dataclass
class PlanResult:
    beats: list[Beat]
    pending_prompts: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


SYSTEM_PROMPT = """You are an experienced documentary editor. The narration below is from a YouTube documentary about classic Hollywood. Plan which footage from the AVAILABLE FILMS should be on screen while each part is spoken.

Rules:
1. Group consecutive cues into beats of roughly 6-20 seconds that share one visual idea. Every cue belongs to exactly one beat, in order, no gaps, no overlaps. Use the cue numbers.
2. "persons": the real people who should be visible on screen (full names as written in the narration). Use [] if nobody specific fits. In an opening or closing summary that recalls several people, list all of them.
3. "films": titles copied exactly from AVAILABLE FILMS that fit best. Prefer films named in the narration. When later cues keep talking about a film named earlier (its story, scenes, making or reception) without repeating the title, keep that film in "films" for those beats too, until the narration moves on to another subject. [] if none is specific.
4. "mentioned_films": films named in the narration (title + year if known), even if not available.
5. "queries": 2-4 short English descriptions of a single film frame that could be shown, using only visible things: people, action, setting, clothing, expression, shot size. Never use names or abstract ideas. For abstract narration (contracts, lawsuits, studio politics) describe a fitting visual with the person, e.g. "woman with a serious determined expression, close-up".
6. "mood": one word. "shot": close-up | medium | wide | any.
7. "archival": true only when the narration states a specific real event (court case, hearing, signing, premiere) where real archival photos or newsreels would be needed instead of fictional film scenes.

Answer with JSON only, no commentary:
{"chapter_persons": ["..."], "beats": [{"cues": [first, last], "persons": [], "films": [], "mentioned_films": [], "queries": [], "mood": "", "shot": "any", "archival": false}]}"""


def _user_prompt(title: str, cues: list[Cue], films: list[FilmInfo], known_persons: list[str]) -> str:
    film_lines = "\n".join(f"- {f.label}" + (f" — on screen: {', '.join(f.people)}" if f.people else "") for f in films)
    lines = [f"CHAPTER: {title}", "", "AVAILABLE FILMS:", film_lines or "- (none)", ""]
    if known_persons:
        lines += ["PEOPLE THAT CAN BE RECOGNISED IN THE FOOTAGE: " + ", ".join(known_persons), ""]
    lines.append("NARRATION CUES:")
    for cue in cues:
        lines.append(f"[{cue.index}] ({format_timestamp(cue.start_ms)}) {cue.text}")
    return "\n".join(lines)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"\(\d{4}\)", "", text.lower())).strip()


def _match_film(name: str, films: list[FilmInfo]) -> FilmInfo | None:
    key = _norm(name)
    if not key:
        return None
    for film in films:
        if _norm(film.title) == key:
            return film
    for film in films:
        title = _norm(film.title)
        if title and (title in key or key in title) and min(len(title), len(key)) >= 4:
            return film
    return None


def _extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(text[start:end + 1])


def _chapter_person(chapter: Chapter) -> list[str]:
    head = re.split(r"\s[—–-]\s|:", chapter.title)[0].strip(" ,.")
    return [head] if head and len(head.split()) <= 4 and head[:1].isupper() and chapter.number else []


def parse_answer(answer: str, cues: list[Cue], chapter: Chapter, films: list[FilmInfo], start_id: int) -> tuple[list[Beat], list[str]]:
    """Validate an LLM answer and repair coverage so every cue belongs to exactly one beat."""
    warnings: list[str] = []
    data = _extract_json(answer)
    chapter_persons = [p for p in data.get("chapter_persons") or [] if isinstance(p, str)]
    by_index = {c.index: pos for pos, c in enumerate(cues)}
    owner: list[int | None] = [None] * len(cues)
    raw_beats = [b for b in data.get("beats") or [] if isinstance(b, dict)]
    for n, beat in enumerate(raw_beats):
        rng = beat.get("cues") or []
        if not (isinstance(rng, list) and rng and all(isinstance(v, int) for v in rng)):
            warnings.append(f"{chapter.label}: beat {n} has invalid cue range, ignored")
            continue
        first, last = min(rng), max(rng)
        for index in range(first, last + 1):
            pos = by_index.get(index)
            if pos is not None and owner[pos] is None:
                owner[pos] = n
    if any(o is None for o in owner):
        warnings.append(f"{chapter.label}: {sum(o is None for o in owner)} cues not covered by the answer; attached to neighbours")
        last_owner = next((o for o in owner if o is not None), None)
        for pos, o in enumerate(owner):
            if o is None:
                owner[pos] = last_owner
            else:
                last_owner = o
    if all(o is None for o in owner):
        raise ValueError("answer has no usable beats")

    beats: list[Beat] = []
    pos = 0
    while pos < len(cues):
        n = owner[pos]
        end = pos
        while end + 1 < len(cues) and owner[end + 1] == n:
            end += 1
        src = raw_beats[n]
        group = cues[pos:end + 1]
        film_names: list[str] = []
        missing: list[str] = []
        for name in [*(src.get("films") or []), *(src.get("mentioned_films") or [])]:
            if not isinstance(name, str):
                continue
            film = _match_film(name, films)
            if film and film.label not in film_names:
                film_names.append(film.label)
            elif not film and name not in missing:
                missing.append(name)
        persons = [p for p in src.get("persons") or [] if isinstance(p, str)]
        transition_to_next = bool(src.get("transition_to_next", False))
        if not persons and not src.get("archival") and not transition_to_next:  # real events/teasers keep no fallback star
            persons = chapter_persons or _chapter_person(chapter)
        queries = [q for q in src.get("queries") or [] if isinstance(q, str) and q.strip()][:4]
        shot = str(src.get("shot") or "any").lower()
        visual_focus = str(src.get("visual_focus") or "auto").lower()
        if visual_focus not in ("person", "scene", "action", "auto"):
            visual_focus = "auto"
        beats.append(Beat(start_id + len(beats), chapter.label, group[0].start_ms, group[-1].end_ms, group[0].index,
                          group[-1].index, " ".join(c.text for c in group), persons, film_names,
                          queries or [_fallback_query(group)], str(src.get("mood") or ""),
                          shot if shot in ("close-up", "medium", "wide") else "any", bool(src.get("archival")),
                          missing, visual_focus=visual_focus, transition_to_next=transition_to_next))
        pos = end + 1
    return beats, warnings


def _fallback_query(cues: list[Cue]) -> str:
    words = " ".join(c.text for c in cues).split()
    return " ".join(words[:20])


def heuristic_beats(cues: list[Cue], chapter: Chapter, films: list[FilmInfo], start_id: int, target_ms: int = 9000) -> list[Beat]:
    persons = _chapter_person(chapter)
    beats: list[Beat] = []
    group: list[Cue] = []
    for i, cue in enumerate(cues):
        group.append(cue)
        long_enough = group[-1].end_ms - group[0].start_ms >= target_ms
        if (long_enough and cue.ends_sentence) or i == len(cues) - 1 or group[-1].end_ms - group[0].start_ms >= 2 * target_ms:
            text = " ".join(c.text for c in group)
            named = [f.label for f in films if _norm(f.title) and _norm(f.title) in _norm(text)]
            beats.append(Beat(start_id + len(beats), chapter.label, group[0].start_ms, group[-1].end_ms, group[0].index,
                              group[-1].index, text, persons, named, [_fallback_query(group)]))
            group = []
    return beats


def build_visual_plan(cues: list[Cue], chapters: list[Chapter], films: list[FilmInfo], mode: str, work_dir: Path,
                      client: ChatClient | None = None, known_persons: list[str] | None = None,
                      web_client=None, progress=print, system_prompt: str | None = None) -> PlanResult:
    work_dir.mkdir(parents=True, exist_ok=True)
    web_failed = False
    known_persons = known_persons or []
    active_prompt = system_prompt or SYSTEM_PROMPT
    result = PlanResult([])
    chapter_starts = [c.start_ms for c in chapters]
    groups: list[tuple[Chapter, list[Cue]]] = []
    for k, chapter in enumerate(chapters):
        end = chapter_starts[k + 1] if k + 1 < len(chapters) else None
        chunk = [c for c in cues if c.start_ms >= chapter.start_ms and (end is None or c.start_ms < end)]
        for part in range(0, len(chunk), MAX_CUES_PER_PROMPT):
            if chunk[part:part + MAX_CUES_PER_PROMPT]:
                groups.append((chapter, chunk[part:part + MAX_CUES_PER_PROMPT]))

    for n, (chapter, chunk) in enumerate(groups, 1):
        start_id = len(result.beats) + 1
        if mode == "none":
            result.beats.extend(heuristic_beats(chunk, chapter, films, start_id))
            continue
        user = _user_prompt(chapter.title, chunk, films, known_persons)
        name = f"{n:02d}_{chapter.label}"
        if mode in ("manual", "web"):
            answer_path = work_dir / f"answer_{name}.json"
            prompt_path = work_dir / f"prompt_{name}.txt"
            prompt_text = active_prompt + "\n\n" + user + "\n"
            prompt_path.write_text(prompt_text, encoding="utf-8")
            if (not answer_path.exists() or not answer_path.read_text(encoding="utf-8").strip()) \
                    and mode == "web" and web_client is not None and not web_failed:
                try:
                    progress(f"web: sending {prompt_path.name} ({n}/{len(groups)})")
                    answer_path.write_text(web_client.ask(prompt_text), encoding="utf-8")
                except Exception as exc:  # keep going in manual mode for whatever is left
                    web_failed = True
                    result.warnings.append(f"web chat stopped at {prompt_path.name}: {exc}")
            if not answer_path.exists() or not answer_path.read_text(encoding="utf-8").strip():
                answer_path.touch()
                result.pending_prompts.append(prompt_path)
                continue
            answer = answer_path.read_text(encoding="utf-8")
        else:
            assert client is not None, "an API client is required for this mode"
            answer = client.complete(active_prompt, user)
        try:
            beats, warnings = parse_answer(answer, chunk, chapter, films, start_id)
            result.warnings.extend(warnings)
        except (ValueError, json.JSONDecodeError) as exc:
            result.warnings.append(f"{name}: could not use the LLM answer ({exc}); heuristic plan used")
            beats = heuristic_beats(chunk, chapter, films, start_id)
        result.beats.extend(beats)
    return result


def save_plan(beats: list[Beat], path: Path) -> None:
    path.write_text(json.dumps([asdict(b) for b in beats], indent=1, ensure_ascii=False), encoding="utf-8")


def load_plan(path: Path) -> list[Beat]:
    allowed = Beat.__dataclass_fields__.keys()
    return [Beat(**{k: v for k, v in row.items() if k in allowed})
            for row in json.loads(path.read_text(encoding="utf-8-sig"))]  # -sig: files saved by Notepad
