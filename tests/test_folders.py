from pathlib import Path

from movie_editor.chapters import Chapter
from movie_editor.folders import apply_folder_locks, chapter_folder, parse_folder, source_folder
from movie_editor.match.assign import Assigner
from movie_editor.script.visual_plan import Beat

from test_match import beats_for, embed_texts, make_pool, timeline


def test_parse_folder_names():
    g = parse_folder("07 - Bette Davis")
    assert (g.number, g.name, g.shared) == (7, "Bette Davis", False)
    assert parse_folder("12.Rita Hayworth").name == "Rita Hayworth"
    assert parse_folder("03").number == 3 and parse_folder("03").name == ""
    assert parse_folder("Mae West").number is None and parse_folder("Mae West").name == "Mae West"
    assert parse_folder("_chung").shared and parse_folder("_chung").name == ""


def test_source_folder(tmp_path):
    (tmp_path / "07 - Bette Davis" / "extra").mkdir(parents=True)
    assert source_folder(tmp_path / "07 - Bette Davis" / "Jezebel (1938).mkv", [tmp_path]) == "07 - Bette Davis"
    assert source_folder(tmp_path / "07 - Bette Davis" / "extra" / "a.mp4", [tmp_path]) == "07 - Bette Davis"
    assert source_folder(tmp_path / "Loose (1950).mkv", [tmp_path]) is None
    assert source_folder(Path("C:/elsewhere/x.mp4"), [tmp_path]) is None


def test_chapter_linked_by_name_before_number():
    groups = [parse_folder(n) for n in ["01 - Olivia de Havilland", "07 - Bette Davis", "08 - Mae West", "_chung"]]
    # script numbering differs from folder numbering: the name wins
    assert chapter_folder(Chapter(1, 8, "Bette Davis. The Actress Who Sued", 0), groups).key == "07 - Bette Davis"
    assert chapter_folder(Chapter(2, 1, "Olivia de Havilland", 0), groups).key == "01 - Olivia de Havilland"
    # heading without a name: fall back to the number
    assert chapter_folder(Chapter(3, 7, "The Actress Who Sued", 0), groups).key == "07 - Bette Davis"
    assert chapter_folder(Chapter(0, 0, "Intro", 0), groups) is None
    # "Davis" alone must not match a partial word
    assert chapter_folder(Chapter(4, None, "Bette Davisson story", 0), groups) is None


def test_beat_naming_another_star_uses_that_folder():
    groups = [parse_folder(n) for n in ["01 - Olivia de Havilland", "05 - Mae West"]]
    chapters = [Chapter(0, 0, "Intro", 0), Chapter(1, 1, "Olivia de Havilland. The Woman Who Changed Hollywood", 1000)]
    beats = [Beat(1, "ch00", 0, 1000, 1, 1, "", [], [], ["q"]),
             Beat(2, "ch01", 1000, 5000, 2, 3, "", ["Olivia de Havilland"], [], ["q"]),
             Beat(3, "ch01", 5000, 9000, 4, 4, "", ["Mae West"], [], ["q"]),
             Beat(4, "ch01", 9000, 12000, 5, 5, "", ["Jack Warner"], [], ["q"]),
             Beat(5, "ch01", 12000, 15000, 6, 6, "", [], [], ["q"])]
    lines = apply_folder_locks(beats, chapters, groups)
    assert [b.folders for b in beats] == [[], ["01 - Olivia de Havilland"], ["05 - Mae West"],
                                          ["01 - Olivia de Havilland"], ["01 - Olivia de Havilland"]]
    assert any("warning" in line and "05 - Mae West" in line for line in lines)


def _folder_pool(n_a, n_b, n_shared, concept_a="stage", concept_b="stage"):
    spec = ([(1, concept_a, [], [], 7000, i) for i in range(n_a)] + [(2, concept_b, [], [], 7000, 100 + i) for i in range(n_b)]
            + [(3, "crowd", [], [], 7000, 200 + i) for i in range(n_shared)])
    pool = make_pool(spec)
    for shot in pool.shots:
        shot.folder = {1: "01 - A", 2: "02 - B", 3: "_shared"}[shot.source_id]
    return pool


def test_locked_chapter_never_leaves_its_folder_while_it_has_footage():
    pool = _folder_pool(80, 80, 0, concept_a="office", concept_b="stage")
    tl = timeline(1.5)
    beats = beats_for(tl, lambda f: ("stage", [], []))  # query fits folder B better ...
    for b in beats:
        b.folders = ["01 - A"]  # ... but the chapter belongs to folder A
    Assigner(tl, beats, pool, embed_texts).run()
    assert all(c.source_path == "film1.mp4" for c in tl.clips)


def test_folder_runs_out_shared_first_then_others():
    pool = _folder_pool(5, 80, 6)
    tl = timeline(1.5)
    beats = beats_for(tl, lambda f: ("stage", [], []))
    for b in beats:
        b.folders = ["01 - A"]
    Assigner(tl, beats, pool, embed_texts).run()
    sources = [c.source_path for c in tl.clips if c.status == "assigned"]
    assert sources.count("film1.mp4") == 5
    assert sources.count("film3.mp4") == 6  # shared folder is used before other chapters' folders
    assert len(sources) == len(tl.clips)  # still no gaps: other folders are the last resort


def test_folder_shots_without_the_star_beat_shared_footage():
    # 4 shots of the star, 30 other shots in her folder, 60 well-matching shared shots
    spec = ([(1, "office", ["Star"], [], 7000, i) for i in range(4)] + [(1, "office", [], [], 7000, 10 + i) for i in range(30)]
            + [(3, "stage", [], [], 7000, 200 + i) for i in range(60)])
    pool = make_pool(spec)
    for shot in pool.shots:
        shot.folder = "01 - Star" if shot.source_id == 1 else "_shared"
    tl = timeline(1.5)
    beats = beats_for(tl, lambda f: ("stage", ["Star"], []))
    for b in beats:
        b.folders = ["01 - Star"]
    Assigner(tl, beats, pool, embed_texts).run()
    sources = [c.source_path for c in tl.clips]
    assert sources.count("film1.mp4") == min(34, len(tl.clips))


def test_recap_naming_several_stars_alternates_folders():
    spec = ([(1, "stage", ["A"], [], 7000, i) for i in range(40)]  # star A: many strong shots
            + [(2, "office", ["B"], [], 7000, 100 + i) for i in range(40)])  # star B: weaker match
    pool = make_pool(spec)
    for shot in pool.shots:
        shot.folder = {1: "01 - A", 2: "02 - B"}[shot.source_id]
    tl = timeline(1.0)
    beats = beats_for(tl, lambda f: ("stage", ["A", "B"], []))
    for b in beats:
        b.folders = ["01 - A", "02 - B"]
    Assigner(tl, beats, pool, embed_texts).run()
    folders = [c.source_path for c in tl.clips]
    runs = max(len(list(g)) for _, g in __import__("itertools").groupby(folders))
    assert runs <= 2 and folders.count("film2.mp4") >= len(folders) // 3


def test_no_folders_means_unchanged_behaviour():
    pool = _folder_pool(40, 40, 0, concept_a="office", concept_b="stage")
    tl = timeline(1.0)
    Assigner(tl, beats_for(tl, lambda f: ("stage", [], [])), pool, embed_texts).run()
    assert sum(c.source_path == "film2.mp4" for c in tl.clips) > len(tl.clips) * 0.8
