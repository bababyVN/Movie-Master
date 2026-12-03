"""Timeline model: integer frame spans, chapter/narration metadata, JSON/CSV IO."""
from __future__ import annotations

import csv
import json
import os
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

from .chapters import Chapter, detect_chapters
from .segmentation import ClipSpan, SegmentationConfig, assert_contiguous, plan_clips
from .srt import SrtDocument
from .timebase import fps_to_str, frame_to_ms, frame_to_seconds, ms_to_frame, parse_fps

SCHEMA_VERSION = 1


@dataclass
class TimelineClip:
    clip_id: int
    filename: str
    chapter: str
    start_frame: int
    end_frame: int
    narration: str = ""
    source_path: str | None = None
    source_start_ms: int | None = None
    status: str = "unassigned"  # unassigned | assigned | placeholder
    render_status: str = "pending"  # pending | ok | padded | failed
    locked: bool = False
    film: str | None = None
    shot_id: int | None = None
    scene_group: int | None = None
    match_score: float | None = None
    confidence: str = ""  # ok | low | spans_cut | missing
    beat_id: int | None = None
    persons: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    alternatives: list[dict] = field(default_factory=list)
    micro_zoom: bool = False
    vlm_status: str = ""  # "" | kept | swapped | rejected
    vlm_reason: str = ""
    overlay_path: str | None = None
    overlay_start_ms: int = 0
    overlay_end_ms: int | None = None
    overlay_pos: str = "right"  # right | left | center
    overlays: list[dict] = field(default_factory=list)
    audio_mode: str = "narrator"  # narrator | source | pause_ambient
    audio_gain_db: float = 0.0
    audio_source_path: str | None = None  # optional override for L-cut / J-cut cross-scene audio
    audio_source_start_ms: int | None = None

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass
class Timeline:
    fps: Fraction
    width: int
    height: int
    total_frames: int
    clips: list[TimelineClip] = field(default_factory=list)
    srt_path: str = ""
    warnings: list[str] = field(default_factory=list)

    def validate(self) -> None:
        assert_contiguous([ClipSpan(c.start_frame, c.end_frame) for c in self.clips], self.total_frames)

    def to_dict(self) -> dict:
        clips = []
        for c in self.clips:
            row = asdict(c)
            row.update(frames=c.frames,
                       timeline_start_ms=frame_to_ms(c.start_frame, self.fps),
                       timeline_end_ms=frame_to_ms(c.end_frame, self.fps),
                       duration_s=float(frame_to_seconds(c.frames, self.fps)))
            clips.append(row)
        return {"schema_version": SCHEMA_VERSION, "fps": fps_to_str(self.fps), "width": self.width,
                "height": self.height, "total_frames": self.total_frames, "srt_path": self.srt_path,
                "warnings": self.warnings, "clips": clips}

    @classmethod
    def from_dict(cls, data: dict) -> "Timeline":
        names = TimelineClip.__dataclass_fields__.keys()
        clips = [TimelineClip(**{k: v for k, v in row.items() if k in names}) for row in data["clips"]]
        tl = cls(parse_fps(data["fps"]), data["width"], data["height"], data["total_frames"], clips,
                 data.get("srt_path", ""), data.get("warnings", []))
        tl.validate()
        return tl

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out_dir / "timeline.json", json.dumps(self.to_dict(), indent=1, ensure_ascii=False))
        self.save_csv(out_dir / "timeline.csv")

    def save_csv(self, path: Path) -> None:
        columns = ["clip_id", "filename", "chapter", "timeline_start_ms", "timeline_end_ms", "start_frame",
                   "end_frame", "frames", "duration_s", "film", "source_path", "source_start_ms", "shot_id",
                   "scene_group", "match_score", "confidence", "audio_mode", "status", "render_status", "narration"]
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in self.to_dict()["clips"]:
                writer.writerow(row)
        os.replace(tmp, path)

    @classmethod
    def load(cls, out_dir: Path) -> "Timeline":
        return cls.from_dict(json.loads((out_dir / "timeline.json").read_text(encoding="utf-8")))


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_timeline(doc: SrtDocument, fps: Fraction, total_frames: int, width: int = 1920, height: int = 1080,
                   config: SegmentationConfig = SegmentationConfig(), srt_path: str = "") -> Timeline:
    cues = doc.valid_cues
    chapters = detect_chapters(cues)
    chapter_frames = [ms_to_frame(ch.start_ms, fps) for ch in chapters]
    spans, warnings = plan_clips(total_frames, cues, fps, config, anchors=chapter_frames)

    digits = max(4, len(str(len(spans))))
    cue_frames = [(ms_to_frame(c.start_ms, fps), ms_to_frame(c.end_ms, fps), c.text) for c in cues]
    clips: list[TimelineClip] = []
    for i, span in enumerate(spans, 1):
        chapter = _chapter_at(chapters, chapter_frames, span.start_frame)
        text = " ".join(t for s, e, t in cue_frames if s < span.end_frame and e > span.start_frame)
        clips.append(TimelineClip(i, f"{i:0{digits}d}_{chapter.label}.mp4", chapter.label,
                                  span.start_frame, span.end_frame, text))
    tl = Timeline(fps, width, height, total_frames, clips, srt_path, warnings)
    tl.validate()
    return tl


def _chapter_at(chapters: list[Chapter], chapter_frames: list[int], frame: int) -> Chapter:
    index = bisect_right(chapter_frames, frame) - 1
    return chapters[max(0, index)]
