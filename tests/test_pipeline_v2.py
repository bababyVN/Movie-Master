from pathlib import Path
import shutil
import subprocess

import pytest
from PIL import Image, ImageDraw

from docu_studio.assets.hunter import HunterState
from docu_studio.assets.media_prep import compute_phash, crop_black_bars_if_needed, detect_black_bars, hamming_distance
from docu_studio.capcut.exporter import export_to_capcut
from docu_studio.planner import enrich_heuristic
from docu_studio.schema import AssetRef, ProjectPlan, StoryBeat


def test_phash_and_hunter_state_dedup(tmp_path: Path):
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.jpg"
    im = Image.new("RGB", (320, 240), (30, 40, 50))
    d = ImageDraw.Draw(im)
    d.rectangle((40, 40, 260, 180), fill=(220, 190, 90))
    im.save(img1, "JPEG")
    im.resize((240, 180)).save(img2, "JPEG")

    h1 = compute_phash(img1)
    h2 = compute_phash(img2)
    assert h1 is not None and h2 is not None
    assert hamming_distance(h1, h2) <= 4

    state = HunterState()
    state.register_photo(img1, "https://example.com/1")
    assert state.is_photo_duplicate(img2) is True

    state.register_yt_window("https://youtube.com/watch?v=abc", 10, 22)
    assert state.yt_window_free("https://youtube.com/watch?v=abc", 15, 25) is False
    assert state.yt_window_free("https://youtube.com/watch?v=abc", 35, 45) is True


def test_black_bar_detection_and_crop(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg missing")
    vid = tmp_path / "pillarboxed.mp4"
    # Create a 640x360 video with 4:3 content in center and black bars on sides (>12% width each)
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=480x360:rate=24:duration=2",
            "-vf", "pad=640:360:80:0:black",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid),
        ],
        check=True,
    )
    crop = detect_black_bars(vid)
    assert crop is not None
    cw, ch, _, _ = crop
    assert cw < 560  # pillars removed
    assert ch >= 340

    clean, cropped = crop_black_bars_if_needed(vid, tmp_path / "clean")
    assert cropped is True
    assert clean.is_file()


def test_heuristic_planner_and_short_clip_split(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg missing")
    short_vid = tmp_path / "short.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(short_vid),
        ],
        check=True,
    )
    alt_photo = tmp_path / "alt.jpg"
    Image.new("RGB", (640, 480), (90, 90, 90)).save(alt_photo, "JPEG")

    plan = ProjectPlan(
        project_name="SplitAndDuck",
        video_title="Rise of Spock",
        beats=[
            StoryBeat(
                beat_id=1,
                start_ms=0,
                end_ms=5000,
                narration="Leonard Nimoy appeared at a 1967 convention.",
                is_section_start=True,
                section_number=1,
                section_title="Convention Fame",
                chosen_asset=AssetRef(path=str(short_vid), media_type="video"),
                alternatives=[AssetRef(path=str(alt_photo), media_type="photo")],
            ),
            StoryBeat(
                beat_id=2,
                start_ms=5000,
                end_ms=9000,
                narration="Leonard Nimoy and Gene Roddenberry reshaped television.",
                chosen_asset=AssetRef(path=str(alt_photo), media_type="photo"),
            ),
        ],
    )
    enrich_heuristic(plan, topic="Star Trek Spock")
    assert plan.beats[0].asset_intent == "archival_photo"
    assert plan.beats[1].lower_third_label == "Leonard Nimoy"

    res = export_to_capcut(plan, drafts_root=tmp_path / "drafts")
    import json
    content = json.loads((res.draft_dir / "draft_content.json").read_text(encoding="utf-8"))
    v1 = next(t for t in content["tracks"] if t["name"] == "V1_MainFootage")
    # Beat 1 (5s) with 2s short video should split into 2 segments + Beat 2 (1 segment) = 3 segments
    assert len(v1["segments"]) == 3
