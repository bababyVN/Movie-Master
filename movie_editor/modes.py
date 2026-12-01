"""Editing mode profiles for the single-core multi-genre pipeline."""
from __future__ import annotations

from dataclasses import dataclass

from .match.assign import MatchConfig
from .script.visual_plan import SYSTEM_PROMPT as CLASSIC_PROMPT
from .segmentation import SegmentationConfig

TOP15_PROMPT = """You are an experienced documentary editor. The narration below is from a YouTube documentary about classic Hollywood. Plan which footage from the AVAILABLE FILMS should be on screen while each part is spoken.

Rules:
1. Group consecutive cues into tight visual beats of roughly 3-8 seconds (never longer than 10 seconds) that share one visual idea. Every cue belongs to exactly one beat, in order, no gaps, no overlaps. Use the cue numbers.
2. "persons": the real people who should be visible on screen (full names as written in the narration). Use [] if nobody specific fits or if the narration is teasing the next star without naming them.
3. "films": titles copied exactly from AVAILABLE FILMS that fit best. Prefer films named in the narration or being discussed. [] if none is specific.
4. "mentioned_films": films named in the narration (title + year if known), even if not available.
5. "visual_focus": "person" when the star's face/expression should be the focus, "scene" when setting/crowd/action/studio B-roll fits better than a talking face, "action" for dynamic physical movement, or "auto".
6. "transition_to_next": true ONLY on chapter-ending teaser beats introducing the next unnamed star (e.g. "But the next star confronted..."), otherwise false.
7. "queries": 2-4 short English visual descriptions of a single film frame using only visible things: people, action, setting, clothing, expression, shot size. Never use names or abstract ideas.
8. "mood": one word. "shot": close-up | medium | wide | any. Vary shot sizes between consecutive beats for visual rhythm.
9. "archival": true only when the narration states a specific real historical event (court case, hearing, signing, premiere) needing real archival photos or newsreels.

Answer with JSON only, no commentary:
{"chapter_persons": ["..."], "beats": [{"cues": [first, last], "persons": [], "films": [], "mentioned_films": [], "visual_focus": "auto", "transition_to_next": false, "queries": [], "mood": "", "shot": "any", "archival": false}]}"""

REVIEW_PROMPT = """You are a sharp movie recap and film review editor. The narration below reviews or retells a film. Plan the exact visual beats from the AVAILABLE FILMS to match each spoken moment at a fast, engaging pace.

Rules:
1. Group consecutive cues into tight beats of 2-6 seconds (every cue belongs to exactly one beat, in order, no gaps, no overlaps).
2. Translate slang, humor, irony, or abstract plot commentary into concrete, literal on-screen actions or expressions in "queries" (2-4 short English frame descriptions: who does what, expression, setting, lighting, shot size). Never use character names or abstract metaphors in "queries".
3. "persons": actors/characters who should appear on screen if known, else [].
4. "films": titles copied from AVAILABLE FILMS that match the scene being discussed.
5. "visual_focus": "action" for plot events/movement, "person" for reactions/dialogue close-ups, "scene" for establishing shots/environments, or "auto".
6. "shot": close-up | medium | wide | any. Alternate shot sizes across consecutive beats.
7. "mood": one word. "archival": false unless real behind-the-scenes/documentary footage is explicitly needed.

Answer with JSON only, no commentary:
{"chapter_persons": ["..."], "beats": [{"cues": [first, last], "persons": [], "films": [], "mentioned_films": [], "visual_focus": "action", "transition_to_next": false, "queries": [], "mood": "", "shot": "any", "archival": false}]}"""

CINEMATIC_PROMPT = """You are a cinematic video essay editor focusing on atmosphere, emotion, lighting, and visual poetry. Plan visual beats from the AVAILABLE FILMS to accompany the narration below.

Rules:
1. Group consecutive cues into flowing beats of roughly 4-10 seconds that share one emotional or visual motif. Every cue belongs to exactly one beat, in order, no gaps, no overlaps.
2. "queries": 2-4 evocative English descriptions of a single frame focusing on lighting, composition, silhouette, gaze, framing, and atmosphere. Never use actor names or abstract nouns.
3. "visual_focus": "person" for intimate emotional portraits, "scene" for atmospheric wide environments/architecture, "action" for poetic motion, or "auto".
4. "shot": close-up | medium | wide | any. Build visual arcs (e.g. wide -> medium -> close-up).
5. "persons": people who should appear if specifically required, else []. "films": matching titles from AVAILABLE FILMS.
6. "mood": one word. "archival": true only for real historical events.

Answer with JSON only, no commentary:
{"chapter_persons": ["..."], "beats": [{"cues": [first, last], "persons": [], "films": [], "mentioned_films": [], "visual_focus": "auto", "transition_to_next": false, "queries": [], "mood": "", "shot": "any", "archival": false}]}"""


@dataclass(frozen=True)
class ModeProfile:
    name: str
    description: str
    segmentation: SegmentationConfig
    match: MatchConfig
    system_prompt: str


MODES: dict[str, ModeProfile] = {
    "top15": ModeProfile(
        name="top15",
        description="Dynamic documentary/listicle pacing (1.5-4.5s, soft face balance, shot rhythm, micro-zoom)",
        segmentation=SegmentationConfig(
            min_ms=1500,
            max_ms=4500,
            pref_low_ms=2200,
            pref_high_ms=3400,
            snap_window_ms=350,
            sentence_cut_cost=0.0,
            clause_cut_cost=0.18,
            pause_cut_cost=0.10,
            line_cut_cost=0.35,
            free_cut_cost=1.0,
            length_weight=0.75,
        ),
        match=MatchConfig(
            w_rel=0.56,
            w_person=0.20,
            w_film=0.10,
            w_quality=0.04,
            w_shot=0.06,
            w_motion=0.04,
            w_intent=0.14,
            archival_newsreel_bonus=0.30,
            person_hard_tier=False,
            other_film_penalty=0.15,
            shot_rhythm_penalty=0.05,
            micro_zoom_static=True,
        ),
        system_prompt=TOP15_PROMPT,
    ),
    "review": ModeProfile(
        name="review",
        description="Fast movie review/recap pacing (1.4-4.8s, chronological plot order, optional source SRT)",
        segmentation=SegmentationConfig(
            min_ms=1400,
            max_ms=4800,
            pref_low_ms=2000,
            pref_high_ms=3200,
            snap_window_ms=350,
            sentence_cut_cost=0.0,
            clause_cut_cost=0.15,
            pause_cut_cost=0.08,
            line_cut_cost=0.35,
            free_cut_cost=1.0,
            length_weight=0.70,
        ),
        match=MatchConfig(
            w_rel=0.48,
            w_person=0.10,
            w_film=0.04,
            w_quality=0.04,
            w_shot=0.04,
            w_motion=0.06,
            w_source_srt=0.08,
            w_intent=0.14,
            archival_newsreel_bonus=0.30,
            person_hard_tier=False,
            other_film_penalty=0.10,
            shot_rhythm_penalty=0.05,
            monotonic_weight=0.26,
            monotonic_sigma=0.22,
            backward_jump_penalty=0.14,
            micro_zoom_static=False,
        ),
        system_prompt=REVIEW_PROMPT,
    ),
    "cinematic": ModeProfile(
        name="cinematic",
        description="Emotional video essay pacing (2.4-6.0s, motion & shot-size arcs, micro-zoom)",
        segmentation=SegmentationConfig(
            min_ms=2400,
            max_ms=6000,
            pref_low_ms=3200,
            pref_high_ms=4800,
            snap_window_ms=450,
            sentence_cut_cost=0.0,
            clause_cut_cost=0.25,
            pause_cut_cost=0.12,
            line_cut_cost=0.40,
            free_cut_cost=1.0,
            length_weight=0.80,
        ),
        match=MatchConfig(
            w_rel=0.52,
            w_person=0.16,
            w_film=0.08,
            w_quality=0.08,
            w_shot=0.08,
            w_motion=0.08,
            w_intent=0.14,
            archival_newsreel_bonus=0.30,
            person_hard_tier=False,
            other_film_penalty=0.15,
            shot_rhythm_penalty=0.07,
            micro_zoom_static=True,
        ),
        system_prompt=CINEMATIC_PROMPT,
    ),
    "classic": ModeProfile(
        name="classic",
        description="Legacy 3-5s documentary settings for backward compatibility",
        segmentation=SegmentationConfig(),
        match=MatchConfig(),
        system_prompt=CLASSIC_PROMPT,
    ),
}

DEFAULT_MODE = "top15"
MODE_NAMES = tuple(MODES.keys())


def get_mode(name: str | None = None) -> ModeProfile:
    key = (name or DEFAULT_MODE).lower()
    if key not in MODES:
        raise ValueError(f"unknown mode {name!r}; expected one of {', '.join(MODE_NAMES)}")
    return MODES[key]
