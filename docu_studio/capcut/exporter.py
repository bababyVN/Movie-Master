"""Export a ProjectPlan into a multi-layer CapCut Desktop (v9.x) project draft."""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import pycapcut as cc
from pycapcut import (
    AudioMaterial,
    AudioSegment,
    ClipSettings,
    KeyframeProperty,
    MixModeType,
    TextBackground,
    TextBorder,
    TextIntro,
    TextSegment,
    TextShadow,
    TextStyle,
    Timerange,
    TrackType,
    VideoMaterial,
    VideoSegment,
)

from ..schema import AssetRef, ProjectPlan, StoryBeat

MS_TO_US = 1000
MIN_NATURAL_SPEED = 0.88


def default_capcut_drafts_dir() -> Path:
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft"


@dataclass
class CapCutExportResult:
    draft_dir: Path
    draft_name: str
    timeline_id: str
    draft_id: str
    total_duration_ms: int
    tracks_created: list[str]
    placeholders_used: int


def _make_placeholder_png(beat: StoryBeat, out_path: Path, width: int, height: int) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        return out_path
    img = Image.new("RGB", (width, height), (20, 22, 28))
    draw = ImageDraw.Draw(img)
    font = None
    for cand in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(cand).is_file():
            font = ImageFont.truetype(cand, 38)
            break
    font = font or ImageFont.load_default()
    lines = [
        f"MISSING VISUAL - BEAT #{beat.beat_id}",
        f"Intent: {beat.asset_intent}",
        f"Query: {', '.join(beat.search_queries[:2])}",
        "",
        beat.narration[:140],
    ]
    draw.multiline_text((100, height // 3), "\n".join(lines), fill=(235, 210, 120), font=font, spacing=14)
    img.save(out_path, "PNG")
    return out_path


def _populate_draft_meta(
    draft_dir: Path,
    draft_name: str,
    draft_id: str,
    total_us: int,
    videos: list[VideoMaterial],
    audios: list[AudioMaterial],
) -> None:
    """Populate CapCut 9.x draft_meta_info.json so imported media stays linked cleanly."""
    now_us = int(time.time() * 1_000_000)
    video_entries = [
        {
            "create_time": int(time.time()),
            "duration": m.duration,
            "extra_info": m.material_name,
            "file_Path": str(Path(m.path).resolve()).replace("\\", "/"),
            "height": m.height,
            "id": m.material_id,
            "import_time": int(time.time()),
            "import_time_ms": int(time.time() * 1000),
            "metetype": "photo" if m.material_type == "photo" else "video",
            "roughcut_time_range": {"duration": -1, "start": -1},
            "sub_time_range": {"duration": -1, "start": -1},
            "type": 0,
            "width": m.width,
        }
        for m in videos
    ]
    audio_entries = [
        {
            "create_time": int(time.time()),
            "duration": m.duration,
            "extra_info": m.material_name,
            "file_Path": str(Path(m.path).resolve()).replace("\\", "/"),
            "height": 0,
            "id": m.material_id,
            "import_time": int(time.time()),
            "import_time_ms": int(time.time() * 1000),
            "metetype": "music",
            "roughcut_time_range": {"duration": -1, "start": -1},
            "sub_time_range": {"duration": -1, "start": -1},
            "type": 0,
            "width": 0,
        }
        for m in audios
    ]
    meta = {
        "cloud_draft_cover": False,
        "cloud_draft_sync": False,
        "draft_cover": "draft_cover.jpg",
        "draft_fold_path": str(draft_dir.resolve()).replace("\\", "/"),
        "draft_id": draft_id,
        "draft_is_ai_packaging_used": False,
        "draft_is_ai_shorts": False,
        "draft_is_ai_translate": False,
        "draft_is_article_video_draft": False,
        "draft_is_cloud_temp_draft": False,
        "draft_is_from_deeplink": "false",
        "draft_is_infinite_canvas_draft": False,
        "draft_is_invisible": False,
        "draft_materials": [
            {"type": 0, "value": video_entries + audio_entries},
            {"type": 1, "value": []},
            {"type": 2, "value": []},
            {"type": 3, "value": []},
            {"type": 6, "value": []},
        ],
        "draft_materials_copied_info": [],
        "draft_name": draft_name,
        "draft_need_rename_folder": False,
        "draft_new_version": "",
        "draft_root_path": str(draft_dir.parent.resolve()),
        "draft_segment_extra_info": [],
        "draft_timeline_materials_size_": 0,
        "draft_type": "",
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_duration": total_us,
    }
    (draft_dir / "draft_meta_info.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _sync_capcut_v9_files(
    draft_dir: Path,
    draft_name: str,
    draft_id: str,
    timeline_id: str,
    total_us: int,
    register_in_root: bool,
) -> None:
    """Sync root draft_content.json with CapCut 9.x Timelines/<id>/draft_content.json & root_meta_info.json."""
    content_path = draft_dir / "draft_content.json"
    content = json.loads(content_path.read_text(encoding="utf-8"))
    content["id"] = timeline_id
    content["name"] = draft_name
    content["new_version"] = "183.0.0"
    content["platform"] = {
        "os": "windows",
        "os_version": "10.0.26300",
        "app_id": 359289,
        "app_version": "9.3.0",
        "app_source": "cc",
        "device_id": "",
        "hard_disk_id": "",
        "mac_address": "",
    }
    content["last_modified_platform"] = dict(content["platform"])
    serialized = json.dumps(content, ensure_ascii=False, indent=2)
    content_path.write_text(serialized, encoding="utf-8")
    (draft_dir / "draft_content.json.bak").write_text(serialized, encoding="utf-8")

    now_us = int(time.time() * 1_000_000)
    timelines_dir = draft_dir / "Timelines"
    tl_sub = timelines_dir / timeline_id
    tl_sub.mkdir(parents=True, exist_ok=True)
    (tl_sub / "draft_content.json").write_text(serialized, encoding="utf-8")
    (tl_sub / "draft_content.json.bak").write_text(serialized, encoding="utf-8")
    project_json = {
        "config": {"color_space": -1, "mixed_track_mode_on": False, "render_index_track_mode_on": False, "use_float_render": False},
        "create_time": now_us,
        "id": str(uuid.uuid4()).upper(),
        "main_timeline_id": timeline_id,
        "timelines": [{"create_time": now_us, "id": timeline_id, "is_marked_delete": False, "name": "Timeline 01", "update_time": now_us}],
        "update_time": now_us,
        "version": 0,
    }
    (timelines_dir / "project.json").write_text(json.dumps(project_json, ensure_ascii=False), encoding="utf-8")

    root_meta_path = draft_dir.parent / "root_meta_info.json"
    if register_in_root:
        if root_meta_path.is_file():
            shutil.copy2(root_meta_path, draft_dir.parent / "root_meta_info.json.bak")
            root_meta = json.loads(root_meta_path.read_text(encoding="utf-8"))
        else:
            root_meta = {
                "all_draft_store": [],
                "draft_ids": 0,
                "root_path": str(draft_dir.parent.resolve()).replace("\\", "/"),
            }
        fold_posix = str(draft_dir.resolve()).replace("\\", "/")
        store = [d for d in root_meta.get("all_draft_store", []) if d.get("draft_name") != draft_name]
        store.insert(
            0,
            {
                "cloud_draft_cover": False,
                "cloud_draft_sync": False,
                "draft_cover": f"{fold_posix}\\draft_cover.jpg",
                "draft_fold_path": fold_posix,
                "draft_id": draft_id,
                "draft_json_file": f"{fold_posix}\\draft_content.json",
                "draft_name": draft_name,
                "draft_new_version": "",
                "draft_root_path": str(draft_dir.parent.resolve()),
                "draft_timeline_materials_size": 0,
                "draft_type": "",
                "streaming_edit_draft_ready": True,
                "tm_draft_create": now_us,
                "tm_draft_modified": now_us,
                "tm_draft_removed": 0,
                "tm_duration": total_us,
            },
        )
        root_meta["all_draft_store"] = store
        root_meta["draft_ids"] = max(int(root_meta.get("draft_ids", 0)) + 1, len(store))
        root_meta_path.write_text(json.dumps(root_meta, ensure_ascii=False), encoding="utf-8")


def _build_visual_segment(
    vmat: VideoMaterial,
    start_us: int,
    dur_us: int,
    source_start_ms: int,
    zoom_in: bool,
) -> VideoSegment:
    """Create a VideoSegment with Ken Burns motion for photos & blurred pillars for narrow media."""
    if vmat.material_type == "photo":
        seg = VideoSegment(vmat, Timerange(start_us, dur_us))
        seg.add_keyframe(KeyframeProperty.uniform_scale, 0, 1.00 if zoom_in else 1.08)
        seg.add_keyframe(KeyframeProperty.uniform_scale, dur_us, 1.08 if zoom_in else 1.00)
    else:
        src_start_us = max(0, source_start_ms * MS_TO_US)
        if vmat.duration - src_start_us < dur_us * MIN_NATURAL_SPEED:
            src_start_us = 0
        avail_us = max(100_000, vmat.duration - src_start_us)
        use_src_dur = min(avail_us, dur_us)
        seg = VideoSegment(
            vmat,
            Timerange(start_us, dur_us),
            source_timerange=Timerange(src_start_us, use_src_dur),
            volume=0.0,
        )
    aspect = (vmat.width / vmat.height) if vmat.height > 0 else 1.77
    if aspect < 1.65:
        seg.add_background_filling("blur", blur=0.62)
    return seg


def export_to_capcut(
    plan: ProjectPlan,
    drafts_root: str | Path | None = None,
    *,
    draft_name: str | None = None,
    allow_replace: bool = True,
    register_in_root: bool = False,
    auto_version_if_locked: bool = True,
) -> CapCutExportResult:
    """Build a multi-layer CapCut Desktop draft from a ProjectPlan."""
    root = Path(drafts_root) if drafts_root else default_capcut_drafts_dir()
    root.mkdir(parents=True, exist_ok=True)
    name = draft_name or plan.project_name
    draft_dir = root / name
    if draft_dir.exists():
        if (draft_dir / ".locked").exists():
            if not auto_version_if_locked:
                raise RuntimeError(f"Draft '{name}' is currently open in CapCut (.locked). Close it or choose a new name.")
            v = 2
            while (root / f"{name}_v{v}").exists() and (root / f"{name}_v{v}" / ".locked").exists():
                v += 1
            name = f"{name}_v{v}"
            draft_dir = root / name
        if draft_dir.exists():
            if not allow_replace:
                raise FileExistsError(f"Draft already exists: {draft_dir}")
            shutil.rmtree(draft_dir)

    folder = cc.DraftFolder(str(root))
    script = folder.create_draft(name, plan.width, plan.height, fps=plan.fps, allow_replace=True)

    tracks_created = [
        "V1_MainFootage",
        "V2_FilmGrain",
        "V3_Vignette",
        "V4_Watermark",
        "T1_TitlesAndSections",
        "T2_LowerThirds",
        "A1_Voiceover",
        "A2_BackgroundMusic",
        "A3_TransitionSFX",
    ]
    script.add_track(TrackType.video, "V1_MainFootage", relative_index=0)
    script.add_track(TrackType.video, "V2_FilmGrain", relative_index=1)
    script.add_track(TrackType.video, "V3_Vignette", relative_index=2)
    script.add_track(TrackType.video, "V4_Watermark", relative_index=3)
    script.add_track(TrackType.text, "T1_TitlesAndSections", relative_index=0)
    script.add_track(TrackType.text, "T2_LowerThirds", relative_index=1)
    script.add_track(TrackType.audio, "A1_Voiceover", relative_index=0)
    script.add_track(TrackType.audio, "A2_BackgroundMusic", relative_index=1)
    script.add_track(TrackType.audio, "A3_TransitionSFX", relative_index=2)

    placeholders_used = 0
    total_end_us = 0
    mat_cache: dict[str, VideoMaterial] = {}
    placeholder_dir = draft_dir / "placeholders"
    duck_swell_points_us: list[tuple[int, int]] = []

    def get_vmat(path_str: str) -> VideoMaterial:
        resolved = str(Path(path_str).resolve())
        if resolved not in mat_cache:
            mat_cache[resolved] = VideoMaterial(resolved)
        return mat_cache[resolved]

    def resolve_asset(asset: AssetRef | None, beat: StoryBeat) -> tuple[VideoMaterial, int, bool]:
        nonlocal placeholders_used
        if asset and Path(asset.path).is_file():
            return get_vmat(asset.path), asset.source_start_ms, False
        ph_path = _make_placeholder_png(beat, placeholder_dir / f"beat_{beat.beat_id:04d}.png", plan.width, plan.height)
        placeholders_used += 1
        return get_vmat(str(ph_path)), 0, True

    # 1. Populate Main Video Track (splitting short video clips cleanly instead of slow-mo stretching)
    for idx, beat in enumerate(plan.beats):
        start_us = beat.start_ms * MS_TO_US
        dur_us = max(500_000, beat.duration_ms * MS_TO_US)
        total_end_us = max(total_end_us, start_us + dur_us)

        vmat, src_ms, _ = resolve_asset(beat.chosen_asset, beat)
        if vmat.material_type == "video":
            src_start_us = max(0, src_ms * MS_TO_US)
            avail_us = max(0, vmat.duration - src_start_us)
            if avail_us < dur_us * MIN_NATURAL_SPEED:
                avail_us = vmat.duration
                src_ms = 0
            # Avoid sluggish <0.88x slow motion by splitting remainder onto an alternative asset
            if avail_us < dur_us * MIN_NATURAL_SPEED and avail_us >= 800_000:
                first_dur = avail_us
                rem_dur = dur_us - first_dur
                script.add_segment(_build_visual_segment(vmat, start_us, first_dur, src_ms, idx % 2 == 0), "V1_MainFootage")
                alt_asset = beat.alternatives[0] if beat.alternatives else None
                alt_mat, alt_src_ms, _ = resolve_asset(alt_asset, beat)
                script.add_segment(
                    _build_visual_segment(alt_mat, start_us + first_dur, rem_dur, alt_src_ms, idx % 2 == 1),
                    "V1_MainFootage",
                )
            else:
                script.add_segment(_build_visual_segment(vmat, start_us, dur_us, src_ms, idx % 2 == 0), "V1_MainFootage")
        else:
            script.add_segment(_build_visual_segment(vmat, start_us, dur_us, 0, idx % 2 == 0), "V1_MainFootage")

        # Title card (after ~30s hook)
        if beat.is_title_card and plan.video_title:
            title_dur = min(dur_us, 2_800_000)
            t_seg = TextSegment(
                plan.video_title,
                Timerange(start_us, title_dur),
                style=TextStyle(size=13.5, bold=True, color=(0.98, 0.82, 0.16), align=1, auto_wrapping=True, max_line_width=0.72),
                border=TextBorder(alpha=0.85, color=(0.05, 0.05, 0.05), width=25.0),
                shadow=TextShadow(alpha=0.90, diffuse=22.0, distance=6.0),
            )
            t_seg.add_keyframe(KeyframeProperty.uniform_scale, 0, 0.88)
            t_seg.add_keyframe(KeyframeProperty.uniform_scale, title_dur, 1.12)
            script.add_segment(t_seg, "T1_TitlesAndSections")
            duck_swell_points_us.append((start_us, start_us + title_dur))

        # Slide-in Section Title ("Number 1\nThe Conversation...")
        if beat.is_section_start and beat.section_number is not None:
            header_text = f"Number {beat.section_number}"
            if beat.section_title:
                header_text += f"\n{beat.section_title}"
            sec_dur = min(dur_us, 3_600_000)
            s_seg = TextSegment(
                header_text,
                Timerange(start_us, sec_dur),
                style=TextStyle(size=9.5, bold=True, color=(1.0, 1.0, 1.0), align=0, line_spacing=4, auto_wrapping=True, max_line_width=0.60),
                clip_settings=ClipSettings(transform_x=-0.52, transform_y=-0.74),
                border=TextBorder(alpha=0.70, color=(0.0, 0.0, 0.0), width=18.0),
                shadow=TextShadow(alpha=0.92, diffuse=18.0, distance=5.0),
            )
            s_seg.add_animation(TextIntro.向右滑动, duration="0.45s")
            script.add_segment(s_seg, "T1_TitlesAndSections")
            duck_swell_points_us.append((start_us, min(total_end_us, start_us + 1_200_000)))

            if plan.sfx_transition_path and Path(plan.sfx_transition_path).is_file():
                sfx_mat = AudioMaterial(str(Path(plan.sfx_transition_path).resolve()))
                sfx_dur = min(sfx_mat.duration, sec_dur)
                script.add_segment(
                    AudioSegment(sfx_mat, Timerange(start_us, sfx_dur), volume=plan.sfx_volume),
                    "A3_TransitionSFX",
                )

        # Orange-yellow Lower-Third Name Banner (width adapts cleanly to label length)
        if beat.lower_third_label:
            lt_dur = min(dur_us, 3_200_000)
            banner_w = round(min(0.42, max(0.18, len(beat.lower_third_label) * 0.014 + 0.06)), 3)
            lt_seg = TextSegment(
                beat.lower_third_label,
                Timerange(start_us, lt_dur),
                style=TextStyle(size=8.8, bold=True, color=(1.0, 1.0, 1.0), align=1),
                clip_settings=ClipSettings(transform_x=-0.58, transform_y=-0.76),
                background=TextBackground(
                    color="#E69417",
                    style=1,
                    alpha=0.96,
                    round_radius=0.04,
                    height=0.12,
                    width=banner_w,
                ),
            )
            lt_seg.add_animation(TextIntro.向右滑动, duration="0.35s")
            script.add_segment(lt_seg, "T2_LowerThirds")

    # 2. Global Overlays (Film Scratch/Grain + Vignette + Watermark)
    if total_end_us > 0 and plan.grain_overlay_path and Path(plan.grain_overlay_path).is_file():
        grain_mat = get_vmat(plan.grain_overlay_path)
        cursor = 0
        while cursor < total_end_us:
            chunk = min(grain_mat.duration, total_end_us - cursor)
            if chunk <= 0:
                break
            g_seg = VideoSegment(
                grain_mat,
                Timerange(cursor, chunk),
                source_timerange=Timerange(0, chunk),
                volume=0.0,
                clip_settings=ClipSettings(alpha=plan.grain_opacity),
            )
            g_seg.set_mix_mode(MixModeType.滤色)
            script.add_segment(g_seg, "V2_FilmGrain")
            cursor += chunk

    if total_end_us > 0 and plan.vignette_path and Path(plan.vignette_path).is_file():
        vig_mat = get_vmat(plan.vignette_path)
        script.add_segment(
            VideoSegment(
                vig_mat,
                Timerange(0, total_end_us),
                clip_settings=ClipSettings(alpha=plan.vignette_opacity),
            ),
            "V3_Vignette",
        )

    if total_end_us > 0 and plan.watermark_path and Path(plan.watermark_path).is_file():
        wm_mat = get_vmat(plan.watermark_path)
        script.add_segment(
            VideoSegment(
                wm_mat,
                Timerange(0, total_end_us),
                clip_settings=ClipSettings(alpha=0.88, scale_x=0.11, scale_y=0.11, transform_x=0.86, transform_y=-0.80),
            ),
            "V4_Watermark",
        )

    # 3. Voiceover & Background Music Tracks (with automatic section-swell volume keyframes)
    audio_mats: list[AudioMaterial] = []
    if plan.voice_path and Path(plan.voice_path).is_file():
        voice_mat = AudioMaterial(str(Path(plan.voice_path).resolve()))
        audio_mats.append(voice_mat)
        script.add_segment(AudioSegment(voice_mat, Timerange(0, voice_mat.duration), volume=1.0), "A1_Voiceover")

    if total_end_us > 0 and plan.bgm_path and Path(plan.bgm_path).is_file():
        bgm_mat = AudioMaterial(str(Path(plan.bgm_path).resolve()))
        audio_mats.append(bgm_mat)
        swell_vol = min(0.32, plan.bgm_volume * 1.9)
        cursor = 0
        while cursor < total_end_us:
            chunk = min(bgm_mat.duration, total_end_us - cursor)
            if chunk <= 0:
                break
            b_seg = AudioSegment(
                bgm_mat,
                Timerange(cursor, chunk),
                source_timerange=Timerange(0, chunk),
                volume=plan.bgm_volume,
            )
            if cursor == 0 and chunk > 2_000_000:
                b_seg.add_fade("1.0s", "1.5s")
            for sw_start, sw_end in duck_swell_points_us:
                if cursor <= sw_start < cursor + chunk - 400_000:
                    rel_s = sw_start - cursor
                    rel_e = min(chunk - 100_000, sw_end - cursor)
                    b_seg.add_keyframe(max(0, rel_s - 250_000), plan.bgm_volume)
                    b_seg.add_keyframe(rel_s + 150_000, swell_vol)
                    b_seg.add_keyframe(rel_e, plan.bgm_volume)
            script.add_segment(b_seg, "A2_BackgroundMusic")
            cursor += chunk

    script.save()

    draft_id = str(uuid.uuid4()).upper()
    timeline_id = str(uuid.uuid4()).upper()
    _populate_draft_meta(draft_dir, name, draft_id, total_end_us, list(mat_cache.values()), audio_mats)
    _sync_capcut_v9_files(draft_dir, name, draft_id, timeline_id, total_end_us, register_in_root=register_in_root)

    return CapCutExportResult(
        draft_dir=draft_dir,
        draft_name=name,
        timeline_id=timeline_id,
        draft_id=draft_id,
        total_duration_ms=total_end_us // MS_TO_US,
        tracks_created=tracks_created,
        placeholders_used=placeholders_used,
    )
