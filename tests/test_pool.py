import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from docu_studio.assets.pool import (
    PoolShot,
    VideoPoolCatalog,
    build_pool_catalog_sheets,
    detect_scene_cuts_ms,
    index_video_pool,
    match_beats_to_pool,
)
from docu_studio.schema import AssetRef, ProjectPlan, StoryBeat


def test_detect_scene_cuts_and_index_pool(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg missing")
    vid = tmp_path / "pool_src.mp4"
    # Concatenate two distinct visual test patterns so scene cut detector sees a cut around 4s
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=4",
            "-f", "lavfi", "-i", "smptebars=size=640x360:rate=24:duration=4",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
        ],
        check=True,
    )
    intervals = detect_scene_cuts_ms(vid, threshold=0.25, min_shot_ms=2500)
    assert len(intervals) >= 2

    sources = [{"id": "src1", "title": "Star Trek The Cage Clip", "url": "local://pool_src", "path": str(vid), "srt_path": "", "query": "Star Trek"}]
    cat = index_video_pool(sources, tmp_path / "pool", topic="Star Trek")
    assert len(cat.shots) >= 2
    sheets = build_pool_catalog_sheets(cat, tmp_path / "pool" / "sheets")
    assert len(sheets) == 1 and sheets[0].is_file()


def test_match_beats_to_pool_prioritizes_video_and_no_reuse(tmp_path: Path):
    vid_a = tmp_path / "a.mp4"
    vid_b = tmp_path / "b.mp4"
    vid_a.write_bytes(b"0")
    vid_b.write_bytes(b"0")
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (640, 480), (80, 80, 80)).save(photo, "JPEG")

    catalog = VideoPoolCatalog(
        topic="Spock",
        shots=[
            PoolShot(1, str(vid_a), "u1", "The Cage", 0, 6000, 640, 480, description="Captain Pike and Spock in The Cage", tags=["cage", "pike", "spock"], clean=True),
            PoolShot(2, str(vid_b), "u2", "Bridge Scene", 0, 6000, 640, 480, description="Spock on Enterprise bridge", tags=["spock", "bridge", "enterprise"], clean=True),
            PoolShot(3, str(vid_a), "u1", "The Cage", 7000, 13000, 640, 480, description="Bad YouTuber talking head", tags=["review"], clean=False),
            PoolShot(4, str(vid_b), "u2", "Bridge Scene", 7000, 13000, 640, 480, description="Spock Vulcan expression close up", tags=["spock", "vulcan"], clean=True),
        ],
    )
    plan = ProjectPlan(
        project_name="PoolMatch",
        video_title="Rise of Spock",
        beats=[
            StoryBeat(1, 0, 4500, "Captain Pike met Spock in The Cage.", asset_intent="movie_clip", search_queries=["The Cage Captain Pike Spock"]),
            StoryBeat(2, 4500, 9000, "Spock stood on the Enterprise bridge.", asset_intent="movie_clip", search_queries=["Spock Enterprise bridge"]),
            StoryBeat(3, 9000, 13500, "Audiences noticed the quiet Vulcan.", asset_intent="bts_clip", search_queries=["Spock Vulcan"]),
            StoryBeat(4, 13500, 18000, "At a 1967 convention he met fans.", asset_intent="archival_photo", chosen_asset=AssetRef(path=str(photo), media_type="photo", qa_status="approved")),
        ],
    )
    stats = match_beats_to_pool(plan, catalog, max_photo_share=0.25)
    assert stats["matched_video"] == 3
    assert plan.beats[0].chosen_asset is not None and plan.beats[0].chosen_asset.source_start_ms == 0
    # Beat 3 must skip clean=False shot 3 and pick shot 4
    assert plan.beats[2].chosen_asset is not None and plan.beats[2].chosen_asset.source_start_ms == 7000
    # Beat 4 stays approved archival photo (1/4 = 25%)
    assert plan.beats[3].chosen_asset is not None and plan.beats[3].chosen_asset.media_type == "photo"
