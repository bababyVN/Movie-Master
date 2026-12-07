import json
from pathlib import Path
from PIL import Image

from docu_studio.assets.overlays import ensure_default_pack
from docu_studio.capcut.exporter import export_to_capcut
from docu_studio.schema import AssetRef, ProjectPlan, StoryBeat


def test_export_to_capcut_creates_v9_multilayer_draft(tmp_path: Path):
    pack = ensure_default_pack(tmp_path / "pack", watermark_label="TEST")
    photo = tmp_path / "still.jpg"
    Image.new("RGB", (800, 600), (60, 70, 80)).save(photo, "JPEG")

    plan = ProjectPlan(
        project_name="UnitTestDraft",
        video_title="Cinema Secrets Test",
        fps=30,
        sfx_transition_path=str(pack["sfx"]),
        watermark_path=str(pack["watermark"]),
        grain_overlay_path=str(pack["grain"]),
        vignette_path=str(pack["vignette"]),
        beats=[
            StoryBeat(
                beat_id=1,
                start_ms=0,
                end_ms=3000,
                narration="Hook",
                is_hook=True,
                is_title_card=True,
                chosen_asset=AssetRef(path=str(photo), media_type="photo", qa_status="approved"),
            ),
            StoryBeat(
                beat_id=2,
                start_ms=3000,
                end_ms=7000,
                narration="Number one, testing section header.",
                section_number=1,
                section_title="Testing Section Header",
                is_section_start=True,
                lower_third_label="Leonard Nimoy",
                # Intentionally leave chosen_asset=None to verify placeholder fallback
            ),
        ],
    )

    drafts_root = tmp_path / "capcut_drafts"
    res = export_to_capcut(plan, drafts_root=drafts_root, register_in_root=True)
    assert res.placeholders_used == 1
    assert (res.draft_dir / "draft_content.json").is_file()
    assert (res.draft_dir / "draft_meta_info.json").is_file()
    assert (res.draft_dir / "Timelines" / "project.json").is_file()
    assert (res.draft_dir / "Timelines" / res.timeline_id / "draft_content.json").is_file()
    assert (drafts_root / "root_meta_info.json").is_file()

    content = json.loads((res.draft_dir / "draft_content.json").read_text(encoding="utf-8"))
    tl_content = json.loads((res.draft_dir / "Timelines" / res.timeline_id / "draft_content.json").read_text(encoding="utf-8"))
    assert content == tl_content
    assert content["platform"]["app_version"] == "9.3.0"
    assert len(content["tracks"]) == 9
    assert len(content["materials"]["canvases"]) >= 1  # 4:3 blur background filling applied
    assert len(content["materials"]["texts"]) == 3  # title card + section header + lower third
