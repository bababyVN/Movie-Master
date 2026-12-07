"""Core data contracts for Docu-Studio storyboards, assets, and CapCut timelines."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

AssetIntent = Literal["movie_clip", "bts_clip", "archival_photo", "auto"]
MediaType = Literal["video", "photo"]


@dataclass
class AssetRef:
    """A verified visual asset (video clip or still photo) ready for CapCut."""

    path: str
    media_type: MediaType
    source_start_ms: int = 0
    source_end_ms: int | None = None
    source_url: str = ""
    licence: str = ""
    qa_status: str = "pending"  # pending | approved | rejected
    qa_reason: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "AssetRef":
        return cls(
            path=str(data["path"]),
            media_type=data.get("media_type", "video"),
            source_start_ms=int(data.get("source_start_ms", 0)),
            source_end_ms=int(data["source_end_ms"]) if data.get("source_end_ms") is not None else None,
            source_url=str(data.get("source_url", "")),
            licence=str(data.get("licence", "")),
            qa_status=str(data.get("qa_status", "pending")),
            qa_reason=str(data.get("qa_reason", "")),
        )


@dataclass
class StoryBeat:
    """One coherent visual beat (typically 3.5-7.0s) in the documentary."""

    beat_id: int
    start_ms: int
    end_ms: int
    narration: str
    section_number: int | None = None
    section_title: str = ""
    is_hook: bool = False
    is_title_card: bool = False
    is_section_start: bool = False
    lower_third_label: str = ""
    asset_intent: AssetIntent = "auto"
    entities: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    chosen_asset: AssetRef | None = None
    alternatives: list[AssetRef] = field(default_factory=list)

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @classmethod
    def from_dict(cls, data: dict) -> "StoryBeat":
        chosen = data.get("chosen_asset")
        alts = data.get("alternatives") or []
        return cls(
            beat_id=int(data["beat_id"]),
            start_ms=int(data["start_ms"]),
            end_ms=int(data["end_ms"]),
            narration=str(data.get("narration", "")),
            section_number=int(data["section_number"]) if data.get("section_number") is not None else None,
            section_title=str(data.get("section_title", "")),
            is_hook=bool(data.get("is_hook", False)),
            is_title_card=bool(data.get("is_title_card", False)),
            is_section_start=bool(data.get("is_section_start", False)),
            lower_third_label=str(data.get("lower_third_label", "")),
            asset_intent=data.get("asset_intent", "auto"),
            entities=list(data.get("entities") or []),
            search_queries=list(data.get("search_queries") or []),
            chosen_asset=AssetRef.from_dict(chosen) if isinstance(chosen, dict) else None,
            alternatives=[AssetRef.from_dict(a) for a in alts if isinstance(a, dict)],
        )


@dataclass
class ProjectPlan:
    """Top-level documentary project specification."""

    project_name: str
    video_title: str
    fps: int = 30
    width: int = 1920
    height: int = 1080
    voice_path: str = ""
    bgm_path: str = ""
    bgm_volume: float = 0.14
    sfx_transition_path: str = ""
    sfx_volume: float = 0.35
    watermark_path: str = ""
    grain_overlay_path: str = ""
    grain_opacity: float = 0.25
    vignette_path: str = ""
    vignette_opacity: float = 0.85
    srt_path: str = ""
    beats: list[StoryBeat] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ProjectPlan":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(
            project_name=str(data["project_name"]),
            video_title=str(data.get("video_title") or data["project_name"]),
            fps=int(data.get("fps", 30)),
            width=int(data.get("width", 1920)),
            height=int(data.get("height", 1080)),
            voice_path=str(data.get("voice_path", "")),
            bgm_path=str(data.get("bgm_path", "")),
            bgm_volume=float(data.get("bgm_volume", 0.14)),
            sfx_transition_path=str(data.get("sfx_transition_path", "")),
            sfx_volume=float(data.get("sfx_volume", 0.35)),
            watermark_path=str(data.get("watermark_path", "")),
            grain_overlay_path=str(data.get("grain_overlay_path", "")),
            grain_opacity=float(data.get("grain_opacity", 0.25)),
            vignette_path=str(data.get("vignette_path", "")),
            vignette_opacity=float(data.get("vignette_opacity", 0.85)),
            srt_path=str(data.get("srt_path", "")),
            beats=[StoryBeat.from_dict(b) for b in (data.get("beats") or [])],
        )
