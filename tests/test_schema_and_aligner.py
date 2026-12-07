from pathlib import Path

from docu_studio.schema import AssetRef, ProjectPlan, StoryBeat
from docu_studio.srt_aligner import cues_to_beats, detect_section_header, parse_srt


def test_detect_section_header_words_and_digits():
    assert detect_section_header("Number one, the conversation that changed television.") == (
        1,
        "The Conversation That Changed Television",
    )
    assert detect_section_header("Number 13: An Impossible Promise") == (13, "An Impossible Promise")
    assert detect_section_header("He was a regular guy.") is None


def test_parse_srt_and_cues_to_beats(tmp_path: Path):
    srt = tmp_path / "sample.srt"
    srt.write_text(
        """1
00:00:00,000 --> 00:00:04,200
In 1964 television changed forever.

2
00:00:04,500 --> 00:00:08,600
Nobody expected a Vulcan to steal the show.

3
00:00:09,000 --> 00:00:13,200
Number one, the conversation that changed television.

4
00:00:13,500 --> 00:00:18,000
Gene Roddenberry pitched an unusual pilot to NBC.
""",
        encoding="utf-8",
    )
    cues = parse_srt(srt)
    assert len(cues) == 4
    beats = cues_to_beats(cues, total_duration_ms=19000)
    assert beats[0].start_ms == 0
    assert beats[-1].end_ms == 19000
    assert any(b.is_title_card for b in beats)
    sec_starts = [b for b in beats if b.is_section_start]
    assert len(sec_starts) == 1
    assert sec_starts[0].section_number == 1


def test_project_plan_roundtrip(tmp_path: Path):
    plan = ProjectPlan(
        project_name="SpockTest",
        video_title="Rise of Spock",
        beats=[
            StoryBeat(
                beat_id=1,
                start_ms=0,
                end_ms=4000,
                narration="Intro hook",
                is_hook=True,
                chosen_asset=AssetRef(path="clip.mp4", media_type="video", qa_status="approved"),
            )
        ],
    )
    p = tmp_path / "storyboard.json"
    plan.save(p)
    loaded = ProjectPlan.load(p)
    assert loaded.project_name == "SpockTest"
    assert loaded.beats[0].chosen_asset is not None
    assert loaded.beats[0].chosen_asset.qa_status == "approved"
