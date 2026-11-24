import json

from movie_editor.chapters import Chapter, detect_chapters
from movie_editor.script.visual_plan import FilmInfo, build_visual_plan, heuristic_beats, parse_answer
from movie_editor.srt import Cue

CHAPTER = Chapter(1, 12, "Rita Hayworth — The Star Who Fought Columbia Pictures.", 0)
CUES = [Cue(i, i * 3000, i * 3000 + 2800, t) for i, t in enumerate([
    "Number 12, Rita Hayworth — The Star.", "Films like Gilda transformed her", "into a symbol of glamour.",
    "She refused.", "And the studio suspended her.", "In 1956 she lost a lawsuit."], start=1)]
FILMS = [FilmInfo("Gilda", 1946, ["Rita Hayworth"]), FilmInfo("Affair in Trinidad", 1952)]


def test_parse_answer_valid_and_film_matching():
    answer = "```json\n" + json.dumps({"chapter_persons": ["Rita Hayworth"], "beats": [
        {"cues": [1, 3], "persons": ["Rita Hayworth"], "films": ["Gilda (1946)"], "mentioned_films": ["Gilda"],
         "queries": ["woman singing on a stage"], "shot": "medium"},
        {"cues": [4, 5], "persons": [], "films": [], "queries": ["woman with a determined expression, close-up"]},
        {"cues": [6, 6], "archival": True, "mentioned_films": ["The Lady from Shanghai (1947)"], "queries": ["courtroom"]},
    ]}) + "\n```"
    beats, warnings = parse_answer(answer, CUES, CHAPTER, FILMS, 1)
    assert not warnings
    assert [(b.cue_first, b.cue_last) for b in beats] == [(1, 3), (4, 5), (6, 6)]
    assert beats[0].films == ["Gilda (1946)"]
    assert beats[1].persons == ["Rita Hayworth"]  # falls back to chapter persons
    assert beats[2].archival and beats[2].mentioned_missing_films == ["The Lady from Shanghai (1947)"]
    assert beats[0].start_ms == CUES[0].start_ms and beats[-1].end_ms == CUES[-1].end_ms


def test_parse_answer_repairs_gaps():
    answer = json.dumps({"beats": [{"cues": [1, 2], "queries": ["a"]}, {"cues": [5, 6], "queries": ["b"]}]})
    beats, warnings = parse_answer(answer, CUES, CHAPTER, FILMS, 1)
    covered = [i for b in beats for i in range(b.cue_first, b.cue_last + 1)]
    assert covered == [1, 2, 3, 4, 5, 6]
    assert warnings


def test_heuristic_covers_all_and_uses_chapter_person():
    beats = heuristic_beats(CUES, CHAPTER, FILMS, 1, target_ms=6000)
    covered = [i for b in beats for i in range(b.cue_first, b.cue_last + 1)]
    assert covered == [1, 2, 3, 4, 5, 6]
    assert all(b.persons == ["Rita Hayworth"] for b in beats)
    assert "Gilda (1946)" in beats[0].films


def test_manual_mode_writes_prompts_then_reads_answers(tmp_path):
    chapters = detect_chapters(CUES)
    result = build_visual_plan(CUES, chapters, FILMS, "manual", tmp_path)
    assert result.pending_prompts and not result.beats
    prompt = result.pending_prompts[0].read_text(encoding="utf-8")
    assert "Gilda (1946)" in prompt and "[2]" in prompt
    answer_file = tmp_path / result.pending_prompts[0].name.replace("prompt_", "answer_").replace(".txt", ".json")
    answer_file.write_text(json.dumps({"beats": [{"cues": [1, 6], "queries": ["x"]}]}), encoding="utf-8")
    result = build_visual_plan(CUES, chapters, FILMS, "manual", tmp_path)
    assert not result.pending_prompts and len(result.beats) == 1


def test_bad_answer_falls_back_to_heuristic(tmp_path):
    chapters = detect_chapters(CUES)
    build_visual_plan(CUES, chapters, FILMS, "manual", tmp_path)
    for f in tmp_path.glob("answer_*.json"):
        f.write_text("sorry, I cannot help", encoding="utf-8")
    result = build_visual_plan(CUES, chapters, FILMS, "manual", tmp_path)
    assert result.beats and any("heuristic" in w for w in result.warnings)
