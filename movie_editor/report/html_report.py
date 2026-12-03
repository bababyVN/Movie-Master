"""Static review report (report.html) and missing footage list (missing_scenes.csv)."""
from __future__ import annotations

import csv
import html
import json
import os
from collections import Counter
from pathlib import Path
from typing import Callable

from ..script.visual_plan import Beat
from ..timebase import format_timestamp, frame_to_ms
from ..timeline import Timeline, TimelineClip

_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;background:#16161d;color:#ddd;margin:20px}
h1{font-size:20px} h2{font-size:16px;margin-top:28px;border-bottom:1px solid #333}
.summary td{padding:2px 12px 2px 0} .grid{display:flex;flex-wrap:wrap;gap:10px}
.card{width:230px;background:#22222c;border-radius:6px;padding:6px;font-size:11px;border:2px solid transparent}
.card img{width:230px;height:130px;object-fit:contain;background:#000;display:block}
.card.low{border-color:#c90} .card.missing{border-color:#d33} .card.spans_cut{border-color:#557}
.ph{width:230px;height:130px;background:#402020;display:flex;align-items:center;justify-content:center;color:#f88}
.n{color:#fff;font-weight:bold} .muted{color:#999} .narr{max-height:58px;overflow:hidden}
.vlm-kept{color:#6d9} .vlm-swapped{color:#5cf;font-weight:bold} .vlm-rejected{color:#f84;font-weight:bold}
"""


def _uri(path: Path | None) -> str | None:
    return path.resolve().as_uri() if path and path.exists() else None


def write_report(timeline: Timeline, beats: list[Beat], out_dir: Path,
                 thumb_for: Callable[[TimelineClip], Path | None], stats: dict | None = None) -> Path:
    fps = timeline.fps
    conf = Counter(c.confidence or c.status for c in timeline.clips)
    films = Counter(c.film for c in timeline.clips if c.film)
    parts = [f"<!doctype html><meta charset='utf-8'><title>Rough cut report</title><style>{_CSS}</style>",
             "<h1>Rough cut report</h1><table class='summary'>",
             f"<tr><td>Clips</td><td>{len(timeline.clips)}</td></tr>",
             f"<tr><td>Duration</td><td>{format_timestamp(frame_to_ms(timeline.total_frames, fps))} "
             f"({timeline.total_frames} frames @ {fps})</td></tr>"]
    for key in ("ok", "spans_cut", "low", "missing"):
        parts.append(f"<tr><td>{key}</td><td>{conf.get(key, 0)}</td></tr>")
    parts.append("<tr><td>Films used</td><td>" + ", ".join(f"{html.escape(f)}: {n}" for f, n in films.most_common()) + "</td></tr>")
    parts.append("</table><p class='muted'>Border: yellow = low confidence, red = missing footage, blue = clip crosses a cut in the film.</p>")

    current_chapter = None
    for clip in timeline.clips:
        if clip.chapter != current_chapter:
            if current_chapter is not None:
                parts.append("</div>")
            current_chapter = clip.chapter
            parts.append(f"<h2>{html.escape(clip.chapter)}</h2><div class='grid'>")
        state = clip.confidence or ("missing" if clip.status != "assigned" else "ok")
        uri = _uri(thumb_for(clip)) if clip.status == "assigned" else None
        image = f"<img loading='lazy' src='{uri}'>" if uri else "<div class='ph'>MISSING FOOTAGE</div>"
        src = ""
        if clip.status == "assigned" and clip.source_start_ms is not None:
            src = f"{html.escape(clip.film or Path(clip.source_path or '').name)} @ {format_timestamp(clip.source_start_ms)}"
        score = f" · score {clip.match_score:.2f}" if clip.match_score is not None else ""
        vlm_html = ""
        if clip.vlm_status:
            vlm_cls = f"vlm-{clip.vlm_status}" if clip.vlm_status in ("kept", "swapped", "rejected") else "muted"
            reason = f": {html.escape(clip.vlm_reason)}" if clip.vlm_reason else ""
            vlm_html = f"<div class='{vlm_cls}'>AI Director ({html.escape(clip.vlm_status)}){reason}</div>"
        parts.append(
            f"<div class='card {state}'>{image}<div><span class='n'>{html.escape(clip.filename)}</span> "
            f"<span class='muted'>{format_timestamp(frame_to_ms(clip.start_frame, fps))} · "
            f"{clip.frames / fps:.2f}s{score}</span></div><div class='muted'>{src}</div>"
            f"<div class='narr'>{html.escape(clip.narration)}</div>"
            f"{vlm_html}"
            f"<div class='muted'>{html.escape(' | '.join(clip.queries[:2]))}</div></div>")
    if current_chapter is not None:
        parts.append("</div>")
    path = out_dir / "report.html"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(parts), encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_missing(timeline: Timeline, beats: list[Beat], out_dir: Path) -> Path:
    path = out_dir / "missing_scenes.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["kind", "clip", "timeline_start", "chapter", "persons", "suggested_search", "narration"])
        for clip in timeline.clips:
            if clip.confidence in ("missing", "low") or clip.vlm_status == "rejected":
                kind = "vlm_rejected" if clip.vlm_status == "rejected" else clip.confidence
                writer.writerow([kind, clip.filename, format_timestamp(frame_to_ms(clip.start_frame, timeline.fps)),
                                 clip.chapter, "; ".join(clip.persons), " | ".join(clip.queries), clip.narration])
        for beat in beats:
            if beat.archival:
                writer.writerow(["needs_archival", "", format_timestamp(beat.start_ms), beat.chapter, "; ".join(beat.persons),
                                 " | ".join(beat.queries), beat.text])
        missing_films = Counter(f for b in beats for f in b.mentioned_missing_films)
        for film, count in missing_films.most_common():
            writer.writerow(["film_not_in_library", "", "", "", "", film, f"mentioned in {count} beat(s)"])
    return path


def collect_edit_notices(timeline: Timeline, beats: list[Beat],
                         subtitle_shots: set[int] | None = None,
                         pool_shots: list | None = None) -> list[dict]:
    """Identify timeline clips that likely still need user inspection or manual replacement."""
    targeted_beats: set[int] = set()
    shot_targets: dict[int, frozenset[int]] = {}
    if pool_shots:
        for s in pool_shots:
            if getattr(s, "target_beats", None):
                targeted_beats.update(s.target_beats)
                shot_targets[s.shot_id] = s.target_beats
    beat_by_id = {b.beat_id: b for b in beats}
    notices: list[dict] = []
    sub_ids = subtitle_shots or set()
    for clip in timeline.clips:
        reasons: list[str] = []
        if clip.status != "assigned" or clip.confidence == "missing":
            reasons.append("missing_footage")
        if clip.vlm_status == "rejected":
            reasons.append("vlm_rejected")
        if clip.confidence == "low":
            reasons.append("low_score")
        if clip.shot_id is not None and clip.shot_id in sub_ids:
            reasons.append("burned_in_subtitles")
        if targeted_beats and clip.beat_id is not None and clip.beat_id not in targeted_beats:
            if clip.beat_id in beat_by_id and beat_by_id[clip.beat_id].queries:
                reasons.append("no_dedicated_source_for_beat")
        elif targeted_beats and clip.beat_id in targeted_beats and clip.shot_id in shot_targets:
            if clip.beat_id not in shot_targets[clip.shot_id]:
                reasons.append("cross_beat_fallback")
        if reasons:
            t_ms = frame_to_ms(clip.start_frame, timeline.fps)
            notices.append({
                "clip": clip.filename,
                "start": format_timestamp(t_ms),
                "reasons": reasons,
                "film": clip.film or "",
                "query": clip.queries[0] if clip.queries else "",
                "narration": clip.narration,
            })
    return notices


def write_edit_notices(timeline: Timeline, beats: list[Beat], out_dir: Path,
                       subtitle_shots: set[int] | None = None,
                       pool_shots: list | None = None) -> tuple[Path, list[dict]]:
    notices = collect_edit_notices(timeline, beats, subtitle_shots=subtitle_shots, pool_shots=pool_shots)
    path = out_dir / "edit_notices.json"
    path.write_text(json.dumps(notices, indent=2, ensure_ascii=False), encoding="utf-8")
    return path, notices
