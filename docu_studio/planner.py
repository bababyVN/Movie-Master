"""Storyboard enricher: populates asset_intent, search_queries, and lower_third_label via Gemini or heuristics."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .schema import ProjectPlan, StoryBeat

_PROPER_NOUN_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:de|van|von|of|the|[A-Z][a-z]+)){1,3})\b")
_STOP_ENTITIES = frozenset({
    "Number One", "Number Two", "Number Three", "Number Four", "Number Five",
    "Number Six", "Number Seven", "Number Eight", "Number Nine", "Number Ten",
    "Cinema Secrets", "The Original", "United States", "New York", "Los Angeles",
})
_ARCHIVAL_HINTS = re.compile(
    r"\b(conventions?|public appearances?|magazines?|newspapers?|photos?|portraits?|born|married|wedding|awards?|emmy|oscar|signing|letters?|memos?|walk of fame)\b",
    re.IGNORECASE,
)
_BTS_HINTS = re.compile(
    r"\b(behind the scenes|on set|makeup|prosthetic|costume|rehearsal|director|producer|pitched|studio|practical joke|prank|interview|audition|contract|screenings?|test audiences?)\b",
    re.IGNORECASE,
)

PLAN_PROMPT = """You are a senior documentary editor planning visuals for a Cinema Secrets / Golden Glamour style documentary.
Topic context: {topic}

Important Pacing Rule: Aim for ~75-85% moving footage ("movie_clip" / "bts_clip") and ONLY ~15-25% "archival_photo" (strictly for conventions, public appearances, magazine covers, or off-set life events). For abstract studio topics (contracts, network notes, test screenings, acting choices), choose "movie_clip" or "bts_clip" showing the matching character/reaction/set.

For EACH beat below, output JSON with:
- beat_id (int)
- asset_intent: "movie_clip" | "bts_clip" | "archival_photo"
- search_queries: 2-3 specific English search strings INCLUDING real people names, episode/film titles, and years (e.g. "Star Trek The Cage Captain Pike", "Leonard Nimoy 1967 convention photo").
- lower_third_label: short name/film label ONLY if a notable person or film is newly introduced here (else "").

Return valid JSON only:
{{"beats": [{{"beat_id": 1, "asset_intent": "movie_clip", "search_queries": ["..."], "lower_third_label": ""}}]}}"""


def enrich_heuristic(plan: ProjectPlan, topic: str = "") -> int:
    """Offline entity & visual-intent enrichment for every StoryBeat."""
    seen_lower_thirds: set[str] = set()
    base_topic = topic.strip() or plan.video_title
    short_topic = " ".join(base_topic.split()[:4])
    updated = 0

    for beat in plan.beats:
        text = beat.narration
        raw_entities = [m.strip(" ,.") for m in _PROPER_NOUN_RE.findall(text)]
        entities = [e for e in dict.fromkeys(raw_entities) if e not in _STOP_ENTITIES and not e.startswith("Number ")]
        beat.entities = entities

        if _ARCHIVAL_HINTS.search(text):
            beat.asset_intent = "archival_photo"
        elif _BTS_HINTS.search(text):
            beat.asset_intent = "bts_clip"
        else:
            beat.asset_intent = "movie_clip"

        queries: list[str] = []
        if entities:
            primary = entities[0]
            if beat.asset_intent == "archival_photo":
                queries.append(f"{primary} vintage photo")
                queries.append(f"{primary} {short_topic}")
            elif beat.asset_intent == "bts_clip":
                queries.append(f"{primary} {short_topic} behind the scenes interview")
                queries.append(f"{primary} {short_topic}")
            else:
                queries.append(f"{short_topic} {primary} scene")
                queries.append(f"{primary} {short_topic}")
        else:
            keywords = " ".join(re.findall(r"[A-Za-z0-9]{4,}", text)[:6])
            queries.append(f"{short_topic} {keywords}".strip())

        beat.search_queries = [q.strip() for q in queries if q.strip()][:3]

        # Lower-third only on first introduction (skip title card & section start to avoid clutter)
        if not beat.is_title_card and not beat.is_section_start and entities and not beat.lower_third_label:
            for ent in entities:
                if ent.lower() not in seen_lower_thirds and len(ent) <= 28:
                    beat.lower_third_label = ent
                    seen_lower_thirds.add(ent.lower())
                    break
        updated += 1
    return updated


def enrich_with_gemini(
    plan: ProjectPlan,
    *,
    topic: str = "",
    batch_size: int = 25,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> int:
    """Use Gemini API in batches to populate high-precision search_queries & lower_third_label."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return enrich_heuristic(plan, topic=topic)

    from google import genai
    client = genai.Client(api_key=key)
    by_id: dict[int, StoryBeat] = {b.beat_id: b for b in plan.beats}
    updated = 0
    seen_lt: set[str] = set()

    for start in range(0, len(plan.beats), batch_size):
        chunk = plan.beats[start:start + batch_size]
        payload = [
            {
                "beat_id": b.beat_id,
                "section": f"{b.section_number}: {b.section_title}" if b.section_number else "Hook",
                "is_section_start": b.is_section_start,
                "is_title_card": b.is_title_card,
                "narration": b.narration,
            }
            for b in chunk
        ]
        prompt = PLAN_PROMPT.format(topic=topic or plan.video_title) + "\n\nBEATS:\n" + json.dumps(payload, indent=2, ensure_ascii=False)
        resp = client.models.generate_content(model=model, contents=prompt)
        m = re.search(r"\{.*\}", resp.text or "", re.DOTALL)
        if not m:
            continue
        rows = json.loads(m.group(0)).get("beats") or []
        for row in rows:
            beat = by_id.get(int(row.get("beat_id", -1)))
            if not beat:
                continue
            intent = str(row.get("asset_intent") or "auto")
            if intent in ("movie_clip", "bts_clip", "archival_photo", "auto"):
                beat.asset_intent = intent  # type: ignore[assignment]
            qs = [str(q).strip() for q in (row.get("search_queries") or []) if str(q).strip()]
            if qs:
                beat.search_queries = qs[:3]
            lt = str(row.get("lower_third_label") or "").strip()
            if lt and not beat.is_section_start and not beat.is_title_card and lt.lower() not in seen_lt:
                beat.lower_third_label = lt
                seen_lt.add(lt.lower())
            updated += 1
    return updated
