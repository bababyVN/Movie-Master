"""Global footage assignment.

1. Score every usable shot for every clip (semantic relevance + person + film + quality).
2. Hard constraints first: excluded flags, shot never reused (STRICT NO REPEAT), no near-duplicates.
   Because a clip window only ever covers shots it consumes, shot exclusivity also guarantees
   that no source interval is used twice.
3. Scarcity-ordered greedy: clips with the fewest good options pick first, so rare footage goes
   where it is needed instead of being spent at the start of the video.
4. One improvement pass in timeline order (swap to a better unused candidate).
5. Diversity: penalties for neighbouring clips from the same scene / same part of a film.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import os
import re
from typing import Callable

import numpy as np

from ..script.visual_plan import Beat
from ..timebase import frame_to_ms, round_half_up
from ..timeline import Timeline, TimelineClip


@dataclass
class PoolShot:
    shot_id: int
    source_id: int
    source_path: str
    film_label: str
    start_ms: int
    end_ms: int
    flags: frozenset[str] = frozenset()
    quality: float = 1.0
    scene_group: int = 0
    persons: frozenset[str] = frozenset()  # lower-case names of user-confirmed people
    has_face: bool = False
    kf_rows: list[int] = field(default_factory=list)
    kf_times: list[int] = field(default_factory=list)
    phashes: list[int] = field(default_factory=list)  # perceptual hashes of the keyframes
    folder: str | None = None  # sub-folder of the movies root ("07 - Bette Davis"); "_..." = shared
    motion: float = 0.0
    shot_size: str = "unknown"  # close-up | medium | wide | unknown
    source_duration_ms: int = 0
    subtitle_text: str = ""
    source_kind: str = "film"  # film | trailer | newsreel | interview | clip | photo
    intent_tags: frozenset[str] = frozenset()
    target_beats: frozenset[int] = frozenset()
    cast_hints: frozenset[str] = frozenset()


@dataclass
class FootagePool:
    shots: list[PoolShot]
    embeddings: np.ndarray  # (K, dim) float32, L2-normalised; rows referenced by PoolShot.kf_rows

    def __post_init__(self) -> None:
        self.shots.sort(key=lambda s: (s.source_id, s.start_ms))
        self.next_in_source: list[int | None] = []
        for i, shot in enumerate(self.shots):
            nxt = i + 1 if i + 1 < len(self.shots) and self.shots[i + 1].source_id == shot.source_id else None
            self.next_in_source.append(nxt)
        self.labeled_persons = set().union(*(s.persons for s in self.shots)) if self.shots else set()


@dataclass
class MatchConfig:
    w_rel: float = 0.50
    w_person: float = 0.30
    w_film: float = 0.15
    w_quality: float = 0.05
    top_k: int = 60
    folder_top_k: int = 400  # candidates per clip from the chapter's own folder (tiers 2-3)
    margin_ms: int = 160
    excluded_flags: frozenset[str] = frozenset({"black", "credits", "blurry", "text", "blank"})
    span_penalty: float = 0.08
    dup_threshold: float = 0.97  # measured on a real film: >=0.97 are near-identical frames only
    phash_max_distance: int = 8  # same still/frame with different captions: 0-2 bits; random pairs: >10
    neighbour_window: int = 3
    same_part_gap_ms: int = 120_000
    max_diversity_penalty: float = 0.12
    folder_rotation_penalty: float = 0.4  # beats naming several stars: same folder as a neighbour
    wrong_person_penalty: float = 0.5
    other_film_penalty: float = 0.5
    other_folder_penalty: float = 0.6
    subtitle_penalty: float = 0.3
    # Photos only fill gaps: footage of the same tier wins unless it fits clearly worse, and at most
    # max_photo_share of the clips may be photos (the ones whose replacement would lose the most stay).
    photo_penalty: float = 0.12
    max_photo_share: float = 0.10
    photo_neighbour_penalty: float = 0.10
    low_confidence: float = 0.35
    alternatives: int = 5
    w_shot: float = 0.0
    w_motion: float = 0.0
    w_source_srt: float = 0.0
    w_intent: float = 0.0
    archival_newsreel_bonus: float = 0.0
    prefer_archival_media: bool = False
    person_hard_tier: bool = True
    shot_rhythm_penalty: float = 0.0
    monotonic_weight: float = 0.0
    monotonic_sigma: float = 0.22
    backward_jump_penalty: float = 0.14
    micro_zoom_static: bool = False


MAX_TIER = 7  # (folder/person/film tier 0-3) * 2 + (1 = footage, 0 = photo)


@dataclass
class Window:
    shot_index: int
    start_ms: int
    consumed: tuple[int, ...]
    spans_cut: bool


@dataclass
class MatchStats:
    assigned: int = 0
    placeholders: int = 0
    low_confidence: int = 0
    locked: int = 0
    photos: int = 0
    per_source: dict[str, int] = field(default_factory=dict)
    per_chapter: dict[str, dict[str, int]] = field(default_factory=dict)


def beat_for_clip(beats: list[Beat], mid_ms: int) -> Beat | None:
    best, best_dist = None, None
    for beat in beats:
        if beat.start_ms <= mid_ms < beat.end_ms:
            return beat
        dist = min(abs(mid_ms - beat.start_ms), abs(mid_ms - beat.end_ms))
        if best_dist is None or dist < best_dist:
            best, best_dist = beat, dist
    return best


def _shot_relevance(pool: FootagePool, query_embs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per shot: max similarity over its keyframes and queries; and the best keyframe time."""
    sims = pool.embeddings @ query_embs.T  # (K, Q)
    best_kf = sims.max(axis=1)
    rel = np.full(len(pool.shots), -1.0, dtype=np.float32)
    best_t = np.zeros(len(pool.shots), dtype=np.int64)
    for i, shot in enumerate(pool.shots):
        if not shot.kf_rows:
            continue
        values = best_kf[shot.kf_rows]
        j = int(values.argmax())
        rel[i] = values[j]
        best_t[i] = shot.kf_times[j]
    return rel, best_t


def _normalise(rel: np.ndarray, usable: np.ndarray) -> np.ndarray:
    values = rel[usable]
    if values.size == 0:
        return np.zeros_like(rel)
    lo, hi = np.percentile(values, 50), np.percentile(values, 99.5)
    if hi - lo < 1e-6:
        return np.where(usable, 0.5, 0.0).astype(np.float32)
    return np.clip((rel - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


_STOPWORDS = frozenset({
    "that", "this", "with", "from", "they", "them", "their", "have", "were", "been", "what", "when", "where",
    "which", "would", "could", "should", "about", "there", "into", "your", "just", "than", "then", "also",
    "more", "some", "only", "very", "after", "before", "will", "while", "being", "through", "between",
})


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{4,}", text.lower()) if w not in _STOPWORDS}


def _shot_size_score(target: str, actual: str) -> float:
    if target in ("any", "unknown", "") or actual in ("unknown", ""):
        return 0.5
    if target == actual:
        return 1.0
    if {target, actual} in ({"close-up", "medium"}, {"medium", "wide"}):
        return 0.5
    return 0.1


def _motion_score(motion: float) -> float:
    if motion < 0.6:
        return 0.2
    if motion <= 12.0:
        return 0.6 + 0.4 * ((motion - 0.6) / 11.4)
    return max(0.5, 1.0 - 0.03 * (motion - 12.0))


class Assigner:
    def __init__(self, timeline: Timeline, beats: list[Beat], pool: FootagePool,
                 embed_texts: Callable[[list[str]], np.ndarray], config: MatchConfig = MatchConfig()):
        self.tl, self.beats, self.pool, self.cfg = timeline, beats, pool, config
        self.fps: Fraction = timeline.fps
        self.embed_texts = embed_texts
        self.usable = np.array([not (s.flags & config.excluded_flags) and bool(s.kf_rows) for s in pool.shots], dtype=bool)
        self.is_photo = np.array(["photo" in s.flags for s in pool.shots], dtype=bool)
        self.shot_keywords = [_keywords(s.subtitle_text) for s in pool.shots] if config.w_source_srt > 0 else []
        self.no_photos = False
        self.photo_clips = 0
        self.used_shots: set[int] = set()
        self.used_vectors: list[np.ndarray] = []
        self.used_hashes: list[int] = []
        self.assignment: dict[int, tuple[Window, float]] = {}  # clip position -> (window, base score)
        self.candidates: dict[int, list[tuple[float, int]]] = {}
        self.best_time: dict[int, np.ndarray] = {}
        self.clip_beat: dict[int, Beat | None] = {}
        self.preferred: dict[int, np.ndarray] = {}

    # ---------- scoring ----------
    def _beat_scores(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        beats_needed = {b.beat_id: b for b in self.clip_beat.values() if b is not None}
        queries = sorted({q for b in beats_needed.values() for q in b.queries})
        if not queries:
            return {}
        q_embs = np.asarray(self.embed_texts(queries), dtype=np.float32)
        q_index = {q: i for i, q in enumerate(queries)}
        out = {}
        for beat in beats_needed.values():
            rows = [q_index[q] for q in beat.queries]
            rel, best_t = _shot_relevance(self.pool, q_embs[rows])
            out[beat.beat_id] = (_normalise(rel, self.usable), best_t)
        return out

    def _score_vector(self, beat: Beat | None, rel: np.ndarray | None,
                      timeline_frac: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        cfg, shots = self.cfg, self.pool.shots
        n = len(shots)
        parts: list[tuple[float, np.ndarray]] = []
        parts.append((cfg.w_rel, rel if rel is not None else np.zeros(n, dtype=np.float32)))
        wanted = {p.lower() for p in (beat.persons if beat else [])}
        is_scene_focus = bool(beat and beat.visual_focus == "scene")
        person = None
        if wanted:
            if wanted & self.pool.labeled_persons:
                person = np.array([
                    1.0 if (s.persons & wanted) else (0.45 if (s.cast_hints & wanted) and not s.persons else 0.0)
                    for s in shots
                ], dtype=np.float32)
            else:  # nobody labelled yet: prefer cast hints, then shots with a visible face
                person = np.array([
                    0.65 if (s.cast_hints & wanted) else (0.5 if s.has_face else 0.0)
                    for s in shots
                ], dtype=np.float32)
            if not is_scene_focus:
                parts.append((cfg.w_person, person))
        film = None
        if beat and beat.films:
            films = set(beat.films)
            film = np.array([1.0 if s.film_label in films else 0.0 for s in shots], dtype=np.float32)
            parts.append((cfg.w_film, film))
        parts.append((cfg.w_quality, np.array([s.quality for s in shots], dtype=np.float32)))
        if cfg.w_shot > 0:
            target_shot = beat.shot if beat else "any"
            parts.append((cfg.w_shot, np.array([_shot_size_score(target_shot, s.shot_size) for s in shots], dtype=np.float32)))
        if cfg.w_motion > 0:
            parts.append((cfg.w_motion, np.array([_motion_score(s.motion) for s in shots], dtype=np.float32)))
        if cfg.w_source_srt > 0 and beat and beat.text:
            b_kw = _keywords(beat.text)
            if b_kw:
                srt_sc = np.array(
                    [min(1.0, len(b_kw & sk) / max(1, min(len(b_kw), 4))) if sk else 0.0 for sk in self.shot_keywords],
                    dtype=np.float32,
                )
                parts.append((cfg.w_source_srt, srt_sc))
        beat_target = np.zeros(n, dtype=bool)
        if cfg.w_intent > 0 and beat is not None:
            b_intent = _keywords(" ".join([beat.text, *beat.mentioned_missing_films, *beat.queries]))
            beat_target = np.array([beat.beat_id in s.target_beats for s in shots], dtype=bool)
            other_beat_target = np.array([bool(s.target_beats) and beat.beat_id not in s.target_beats for s in shots], dtype=bool)
            intent_sc = np.array([
                1.0 if beat.beat_id in s.target_beats
                else (min(1.0, len(s.intent_tags & b_intent) / 2.0) if (s.intent_tags and b_intent) else 0.0)
                for s in shots
            ], dtype=np.float32)
            parts.append((cfg.w_intent, intent_sc))
        else:
            other_beat_target = np.zeros(n, dtype=bool)
        if cfg.monotonic_weight > 0 and timeline_frac is not None:
            sigma = max(1e-3, cfg.monotonic_sigma)
            chrono = np.array(
                [math.exp(-(((s.start_ms / s.source_duration_ms) - timeline_frac) / sigma) ** 2)
                 if s.source_duration_ms > 0 else 0.5 for s in shots],
                dtype=np.float32,
            )
            parts.append((cfg.monotonic_weight, chrono))
        total_w = sum(w for w, _ in parts)
        score = sum(w * v for w, v in parts) / total_w
        if beat_target.any():
            score = np.where(beat_target, score + 0.20, score)
        if other_beat_target.any():
            score = np.where(other_beat_target, score - 0.14, score)
        if cfg.archival_newsreel_bonus > 0 and beat is not None:
            if beat.archival:
                kinds = ("newsreel", "interview", "stock", "photo", "clip") if cfg.prefer_archival_media else ("newsreel", "interview")
                archival_media = np.array([s.source_kind in kinds for s in shots], dtype=bool)
                score = np.where(archival_media, score + cfg.archival_newsreel_bonus, score)
            elif cfg.prefer_archival_media and not beat.films:
                archival_media = np.array([s.source_kind in ("newsreel", "interview", "stock", "photo", "clip") for s in shots], dtype=bool)
                score = np.where(archival_media, score + cfg.archival_newsreel_bonus * 0.6, score)
        if cfg.subtitle_penalty:
            subtitled = np.array(["subtitles" in s.flags for s in shots])
            score = np.where(subtitled, score - cfg.subtitle_penalty, score)
        if cfg.photo_penalty:
            score = np.where(self.is_photo, score - cfg.photo_penalty, score)
        preferred = np.ones(n, dtype=bool)
        in_folder = np.zeros(n, dtype=bool)
        shared_fallback = np.zeros(n, dtype=bool)
        if beat and beat.folders:
            # Chapter lock: the chapter's own folder first, then shared folders ("_..."), other folders last.
            allowed = set(beat.folders)
            in_folder = np.array([s.folder in allowed for s in shots], dtype=bool)
            if not (in_folder & self.usable).any():
                in_folder[:] = False
            else:
                shared_fallback = ~in_folder & np.array([bool(s.folder) and s.folder.startswith("_") for s in shots])
                score = np.where(in_folder | shared_fallback, score, score - cfg.other_folder_penalty)
                preferred &= in_folder
        if (preferred & beat_target & self.usable).any() and (
            rel is None or float(rel[preferred & beat_target & self.usable].max()) >= 0.14
        ):
            preferred &= beat_target
        if wanted:
            # Penalise ONLY shots confirmed to show a DIFFERENT person; unlabelled shots stay available as clean B-roll/fallback.
            other_star = np.array([bool(s.persons) and not (s.persons & wanted) for s in shots], dtype=bool)
            score = np.where(other_star, score - cfg.wrong_person_penalty, score)
            if cfg.person_hard_tier and not is_scene_focus and (wanted & self.pool.labeled_persons):
                if person is not None and (preferred & (person > 0) & self.usable).any():
                    preferred &= person > 0
        if film is not None and film.any():
            score = np.where(film > 0, score, score - cfg.other_film_penalty)
            if (preferred & (film > 0) & self.usable).any():
                preferred &= film > 0
        # Tier: 3 = right folder+person+film, 2 = rest of the chapter's folder, 1 = shared folders, 0 = anything else.
        tier = np.select([preferred, in_folder, shared_fallback], [3, 2, 1], 0).astype(np.int8)
        # Each tier is split in two: footage above photos. A photo only wins when it has something the footage
        # lacks (the right person/film/folder), or in archival/doc_external non-film beats where photos belong.
        footage_first = ~self.is_photo | bool(beat and beat.archival) | (cfg.prefer_archival_media and not (beat and beat.films))
        tier = (tier * 2 + footage_first).astype(np.int8)
        # Keep penalised scores positive but still ordered (a flat floor would make fallbacks random).
        score = np.where(score > 0.01, score, 0.01 * np.exp(np.minimum(score - 0.01, 0.0) * 4.0))
        return np.where(self.usable, score, -1.0), tier

    def _clip_duration_ms(self, clip: TimelineClip) -> int:
        return round_half_up(Fraction(clip.frames) * 1000 / self.fps)

    # ---------- windows / constraints ----------
    def _window(self, shot_index: int, duration_ms: int, best_t: int) -> Window | None:
        shot = self.pool.shots[shot_index]
        margin = self.cfg.margin_ms
        lo, hi = shot.start_ms + margin, shot.end_ms - margin
        if hi - lo >= duration_ms:
            start = min(max(best_t - duration_ms // 2, lo), hi - duration_ms)
            return Window(shot_index, start, (shot_index,), False)
        start = lo
        end = start + duration_ms
        consumed = [shot_index]
        cursor = shot_index
        while self.pool.shots[cursor].end_ms - margin < end:
            nxt = self.pool.next_in_source[cursor]
            if nxt is None or not self.usable[nxt]:
                return None
            cursor = nxt
            consumed.append(cursor)
        return Window(shot_index, start, tuple(consumed), True)

    def _free(self, window: Window) -> bool:
        return not any(i in self.used_shots for i in window.consumed)

    def _is_duplicate(self, shot_index: int) -> bool:
        if not self.used_vectors:
            return False
        shot = self.pool.shots[shot_index]
        if shot.phashes and self.used_hashes:
            h = shot.phashes[len(shot.phashes) // 2]
            limit = self.cfg.phash_max_distance
            if any((h ^ u).bit_count() <= limit for u in self.used_hashes):
                return True
        vec = self.pool.embeddings[shot.kf_rows[len(shot.kf_rows) // 2]]
        return bool((np.stack(self.used_vectors) @ vec).max() >= self.cfg.dup_threshold)

    def _neighbour_penalty(self, pos: int, window: Window) -> float:
        shot = self.pool.shots[window.shot_index]
        beat = self.clip_beat.get(pos)
        rotate_folders = bool(beat and len(beat.folders) > 1)  # a recap naming several stars: alternate them
        penalty = rotation = rhythm = chrono_pen = 0.0
        for other in range(pos - self.cfg.neighbour_window, pos + self.cfg.neighbour_window + 1):
            if other == pos or other not in self.assignment:
                continue
            o_shot = self.pool.shots[self.assignment[other][0].shot_index]
            factor = 1.0 if abs(other - pos) == 1 else 0.5
            if abs(other - pos) == 1 and self.cfg.shot_rhythm_penalty > 0:
                if shot.shot_size in ("close-up", "wide") and o_shot.shot_size == shot.shot_size:
                    rhythm += self.cfg.shot_rhythm_penalty
            if rotate_folders and shot.folder and o_shot.folder == shot.folder:
                rotation += self.cfg.folder_rotation_penalty * factor
            if self.is_photo[window.shot_index] and self.is_photo[self.assignment[other][0].shot_index]:
                penalty += self.cfg.photo_neighbour_penalty * factor
            if o_shot.source_id != shot.source_id:
                continue
            if self.cfg.monotonic_weight > 0:
                if (other < pos and shot.start_ms < o_shot.start_ms) or (other > pos and shot.start_ms > o_shot.start_ms):
                    chrono_pen += self.cfg.backward_jump_penalty * factor
            else:
                if o_shot.scene_group == shot.scene_group:
                    penalty += 0.12 * factor
                elif abs(o_shot.start_ms - shot.start_ms) < self.cfg.same_part_gap_ms:
                    penalty += 0.05 * factor
        # Diversity must never outweigh the right person/film (those terms are worth >= 0.15).
        # Rotation between the stars of a recap is not capped: every option there is a right person.
        chrono_cap = self.cfg.backward_jump_penalty * 1.5
        return min(penalty, self.cfg.max_diversity_penalty) + rotation + rhythm + min(chrono_pen, chrono_cap)

    def _take(self, pos: int, window: Window, score: float) -> None:
        self.assignment[pos] = (window, score)
        self.used_shots.update(window.consumed)
        shot = self.pool.shots[window.shot_index]
        self.used_vectors.append(self.pool.embeddings[shot.kf_rows[len(shot.kf_rows) // 2]])
        self.used_hashes.extend(shot.phashes)

    def _release(self, pos: int) -> None:
        window, _ = self.assignment.pop(pos)
        self.used_shots.difference_update(window.consumed)
        shot = self.pool.shots[window.shot_index]
        for h in shot.phashes:
            self.used_hashes.remove(h)
        vec = self.pool.embeddings[shot.kf_rows[len(shot.kf_rows) // 2]]
        for k, v in enumerate(self.used_vectors):
            if v is vec or np.array_equal(v, vec):
                self.used_vectors.pop(k)
                break

    def _best_option(self, pos: int, exclude_current: bool = False) -> tuple[Window, float, float] | None:
        clip = self.tl.clips[pos]
        duration = self._clip_duration_ms(clip)
        best, best_key = None, None
        preferred = self.preferred[pos]
        for base, shot_index in self.candidates.get(pos, []):
            tier = int(preferred[shot_index])
            if best_key is not None and (tier < best_key[0] or (tier == best_key[0] and base <= best_key[1])):
                break  # sorted by (tier, base); penalties only lower the score
            if shot_index in self.used_shots or (self.no_photos and self.is_photo[shot_index]) \
                    or self._is_duplicate(shot_index):
                continue
            window = self._window(shot_index, duration, int(self.best_time[pos][shot_index]))
            if window is None or not self._free(window):
                continue
            total = self._total(pos, window, base)
            if best_key is None or (tier, total) > best_key:
                best, best_key = (window, base, total), (tier, total)
        return best

    def _total(self, pos: int, window: Window, base: float) -> float:
        return base - self._neighbour_penalty(pos, window) - (self.cfg.span_penalty if window.spans_cut else 0.0)

    def _key(self, pos: int, window: Window, base: float) -> tuple[int, float]:
        return int(self.preferred[pos][window.shot_index]), self._total(pos, window, base)

    def _global_matching(self, positions: list[int]) -> dict[int, tuple[int, float]]:
        """Min-cost bipartite matching clips x shots (one shot per clip, one clip per shot).

        Each clip also gets a private dummy column (= no footage) so a full matching always exists.
        Constraints that are not pairwise (multi-shot windows, near-duplicates, neighbour diversity)
        are enforced afterwards by the repair and improvement passes.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import min_weight_full_bipartite_matching

        rows, cols, costs = [], [], []
        column_of: dict[int, int] = {}
        shot_of_column: list[int] = []
        for r, pos in enumerate(positions):
            duration = self._clip_duration_ms(self.tl.clips[pos])
            for base, shot_index in self.candidates.get(pos, []):
                if base <= 0 or shot_index in self.used_shots:
                    continue
                if self._window(shot_index, duration, int(self.best_time[pos][shot_index])) is None:
                    continue
                if shot_index not in column_of:
                    column_of[shot_index] = len(shot_of_column)
                    shot_of_column.append(shot_index)
                rows.append(r)
                cols.append(column_of[shot_index])
                costs.append(1.5 * (MAX_TIER - int(self.preferred[pos][shot_index])) + 2.0 - base)
        n_real = len(shot_of_column)
        for r in range(len(positions)):
            rows.append(r)
            cols.append(n_real + r)
            costs.append(1.5 * MAX_TIER + 4.0)  # above any real option: an empty clip is the last resort
        if not positions:
            return {}
        graph = csr_matrix((costs, (rows, cols)), shape=(len(positions), n_real + len(positions)))
        row_ind, col_ind = min_weight_full_bipartite_matching(graph)
        result: dict[int, tuple[int, float]] = {}
        for r, c in zip(row_ind, col_ind):
            if c < n_real:
                pos = positions[r]
                shot_index = shot_of_column[c]
                base = next(b for b, s in self.candidates[pos] if s == shot_index)
                result[pos] = (shot_index, base)
        return result

    # ---------- main ----------
    def _prepare_candidates(self) -> list[int]:
        clips = self.tl.clips
        for pos, clip in enumerate(clips):
            mid = frame_to_ms((clip.start_frame + clip.end_frame) // 2, self.fps)
            self.clip_beat[pos] = beat_for_clip(self.beats, mid)
        beat_scores = self._beat_scores()
        empty_t = np.zeros(len(self.pool.shots), dtype=np.int64)
        vector_cache: dict[tuple[int | None, int | None], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        locked_positions: list[int] = []

        for pos, clip in enumerate(clips):
            if clip.locked:
                locked_positions.append(pos)
                continue
            beat = self.clip_beat[pos]
            key = beat.beat_id if beat else None
            bucket = round((pos / max(1, len(clips) - 1)) * 50) if self.cfg.monotonic_weight > 0 else None
            cache_key = (key, bucket)
            if cache_key not in vector_cache:
                rel, best_t = beat_scores.get(key, (None, empty_t)) if key is not None else (None, empty_t)
                t_frac = (bucket / 50.0) if bucket is not None else None
                scores, preferred = self._score_vector(beat, rel, timeline_frac=t_frac)
                vector_cache[cache_key] = (scores, best_t, preferred)
            scores, best_t, preferred = vector_cache[cache_key]
            self.best_time[pos] = best_t
            self.preferred[pos] = preferred
            k = min(self.cfg.top_k, int(self.usable.sum()))  # per tier; see folder_top_k below
            if k <= 0:
                self.candidates[pos] = []
                continue
            picks = []
            for tier in np.unique(preferred):  # top-k per tier, so a fallback tier always has candidates
                idx = np.flatnonzero((preferred == tier) & (scores >= 0))
                if idx.size:
                    # The chapter's own folder gets a much deeper list: a long chapter must be able to use all of
                    # its footage before anything from another folder is considered.
                    kk = min(self.cfg.folder_top_k if tier >= 4 else k, idx.size)
                    picks.append(idx[np.argpartition(-scores[idx], kk - 1)[:kk]])
            top = np.concatenate(picks) if picks else np.zeros(0, dtype=np.int64)
            top = top[np.lexsort((-scores[top], -preferred[top].astype(np.int16)))]
            self.candidates[pos] = [(float(scores[i]), int(i)) for i in top if scores[i] >= 0]
        return locked_positions

    def hydrate_from_timeline(self) -> None:
        """Populate candidate lists and current assignments from an already-matched Timeline (for VLM rerank)."""
        self._prepare_candidates()
        shot_by_id = {s.shot_id: i for i, s in enumerate(self.pool.shots)}
        by_path = {}
        for i, s in enumerate(self.pool.shots):
            by_path.setdefault(os.path.normcase(os.path.normpath(s.source_path)), []).append((i, s))
        margin = self.cfg.margin_ms
        for pos, clip in enumerate(self.tl.clips):
            if clip.status != "assigned":
                continue
            shot_index = shot_by_id.get(clip.shot_id) if clip.shot_id is not None else None
            if shot_index is None or (clip.source_path and os.path.normcase(os.path.normpath(self.pool.shots[shot_index].source_path)) != os.path.normcase(os.path.normpath(clip.source_path))):
                shot_index = None
                if clip.source_path:
                    cands = by_path.get(os.path.normcase(os.path.normpath(clip.source_path)), [])
                    t_ms = clip.source_start_ms if clip.source_start_ms is not None else 0
                    for idx, s in cands:
                        if s.start_ms <= t_ms <= s.end_ms:
                            shot_index = idx
                            break
                    if shot_index is None and cands:
                        shot_index = min(cands, key=lambda item: abs(item[1].start_ms - t_ms))[0]
            if shot_index is None:
                continue
            start_ms = clip.source_start_ms if clip.source_start_ms is not None else self.pool.shots[shot_index].start_ms
            duration = self._clip_duration_ms(clip)
            end_ms = start_ms + duration
            consumed = [shot_index]
            cursor = shot_index
            while self.pool.shots[cursor].end_ms - margin < end_ms:
                nxt = self.pool.next_in_source[cursor]
                if nxt is None:
                    break
                cursor = nxt
                consumed.append(cursor)
            spans_cut = len(consumed) > 1 or clip.confidence == "spans_cut"
            window = Window(shot_index, start_ms, tuple(consumed), spans_cut)
            if clip.locked:
                self.used_shots.update(window.consumed)
                continue
            base = float(clip.match_score) if clip.match_score is not None else 0.5
            self._take(pos, window, base)

    def run(self) -> MatchStats:
        clips = self.tl.clips
        stats = MatchStats()
        locked_positions = self._prepare_candidates()
        for pos in locked_positions:
            clip = clips[pos]
            stats.locked += 1
            if clip.shot_id is not None:
                for i, s in enumerate(self.pool.shots):
                    if s.shot_id == clip.shot_id:
                        self.used_shots.add(i)

        def scarcity(pos: int) -> tuple[int, float]:
            cands = self.candidates.get(pos, [])
            if not cands:
                return (0, 0.0)
            best = cands[0][0]
            return (sum(1 for s, _ in cands if s >= 0.85 * best), -best)

        free_positions = [p for p in range(len(clips)) if not clips[p].locked]
        matched = self._global_matching(free_positions)
        deferred = [p for p in free_positions if p not in matched]
        for pos in sorted(matched, key=lambda p: -matched[p][1]):
            shot_index, base = matched[pos]
            window = self._window(shot_index, self._clip_duration_ms(clips[pos]), int(self.best_time[pos][shot_index]))
            if window is not None and self._free(window) and not self._is_duplicate(shot_index):
                self._take(pos, window, base)
            else:
                deferred.append(pos)
        for pos in sorted(deferred, key=scarcity):
            option = self._best_option(pos)
            if option:
                self._take(pos, option[0], option[1])

        for pos in range(len(clips)):  # improvement pass
            if pos not in self.assignment:
                continue
            current_window, current_base = self.assignment[pos]
            tier, current_total = self._key(pos, current_window, current_base)
            self._release(pos)
            option = self._best_option(pos)
            if option and self._key(pos, option[0], option[1]) > (tier, current_total + 0.02):
                self._take(pos, option[0], option[1])
            else:
                self._take(pos, current_window, current_base)

        self._limit_photos(len(free_positions))
        stats.photos = self.photo_clips
        self._write_back(stats)
        return stats

    def _limit_photos(self, n_free: int) -> None:
        """Replace photos by footage until at most max_photo_share of the clips are photos.
        Photos whose best footage replacement would lose the most (tier first, then score) are kept."""
        limit = int(self.cfg.max_photo_share * n_free)
        positions = [p for p, (w, _) in self.assignment.items() if self.is_photo[w.shot_index]]
        if len(positions) > limit:
            self.no_photos = True
            losses = []
            for pos in positions:
                window, base = self.assignment[pos]
                tier, total = self._key(pos, window, base)
                self._release(pos)
                alt = self._best_option(pos)
                self._take(pos, window, base)
                alt_tier, alt_total = self._key(pos, alt[0], alt[1]) if alt else (-1, -9.0)
                losses.append((tier - alt_tier, total - alt_total, pos))
            ranked = [pos for *_, pos in sorted(losses, reverse=True)]
            keep: list[int] = []
            for pos in ranked:  # biggest loss first, preferably not next to another kept photo
                if len(keep) < limit and all(abs(pos - k) > 1 for k in keep):
                    keep.append(pos)
            keep += [p for p in ranked if p not in keep][:limit - len(keep)]
            for pos in [p for p in ranked if p not in keep]:
                window, base = self.assignment[pos]
                self._release(pos)
                alt = self._best_option(pos)
                if alt:
                    self._take(pos, alt[0], alt[1])
                else:
                    self._take(pos, window, base)  # nothing else left: an on-topic photo beats an empty clip
            self.no_photos = False
        self.photo_clips = sum(1 for w, _ in self.assignment.values() if self.is_photo[w.shot_index])

    def _write_back(self, stats: MatchStats) -> None:
        for pos, clip in enumerate(self.tl.clips):
            if clip.locked:
                continue
            beat = self.clip_beat.get(pos)
            chapter_stats = stats.per_chapter.setdefault(clip.chapter, {"clips": 0, "missing": 0, "low": 0})
            chapter_stats["clips"] += 1
            if pos not in self.assignment:
                clip.status, clip.source_path, clip.source_start_ms = "placeholder", None, None
                clip.shot_id, clip.match_score, clip.confidence = None, None, "missing"
                clip.micro_zoom = False
                stats.placeholders += 1
                chapter_stats["missing"] += 1
            else:
                window, base = self.assignment[pos]
                shot = self.pool.shots[window.shot_index]
                clip.status, clip.source_path, clip.source_start_ms = "assigned", shot.source_path, window.start_ms
                clip.shot_id, clip.scene_group = shot.shot_id, shot.scene_group
                clip.match_score = round(base, 4)
                clip.film = shot.film_label
                clip.confidence = "low" if base < self.cfg.low_confidence else ("spans_cut" if window.spans_cut else "ok")
                clip.micro_zoom = bool(self.cfg.micro_zoom_static and "static" in shot.flags and "photo" not in shot.flags)
                stats.assigned += 1
                stats.per_source[shot.film_label] = stats.per_source.get(shot.film_label, 0) + 1
                if base < self.cfg.low_confidence:
                    stats.low_confidence += 1
                    chapter_stats["low"] += 1
            if beat:
                clip.beat_id = beat.beat_id
                clip.queries = list(beat.queries)
                clip.persons = list(beat.persons)
            clip.alternatives = self._alternatives(pos)

    def _alternatives(self, pos: int) -> list[dict]:
        clip = self.tl.clips[pos]
        duration = self._clip_duration_ms(clip)
        out = []
        for base, shot_index in self.candidates.get(pos, []):
            if shot_index in self.used_shots or self._is_duplicate(shot_index):
                continue
            window = self._window(shot_index, duration, int(self.best_time[pos][shot_index]))
            if window is None or not self._free(window):
                continue
            shot = self.pool.shots[shot_index]
            out.append({"shot_id": shot.shot_id, "source_path": shot.source_path, "film": shot.film_label,
                        "source_start_ms": window.start_ms, "score": round(base, 4)})
            if len(out) >= self.cfg.alternatives:
                break
        return out
