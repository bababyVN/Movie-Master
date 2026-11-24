from movie_editor.chapters import detect_chapters
from movie_editor.srt import Cue, parse_srt, write_srt

BASIC = """1
00:00:01,000 --> 00:00:03,500
Hello world.

2
00:00:03,500 --> 00:00:06,250
Second line
continues here

3
00:00:10,001 --> 00:00:12,999
Third, after a gap!
"""


def test_parse_basic():
    doc = parse_srt(BASIC)
    assert [(c.start_ms, c.end_ms) for c in doc.cues] == [(1000, 3500), (3500, 6250), (10001, 12999)]
    assert doc.cues[1].text == "Second line continues here"
    assert doc.end_ms == 12999
    assert [i.kind for i in doc.issues] == ["gap"]


def test_bom_crlf_period_and_unicode():
    text = "\ufeff1\r\n00:00:00.5 --> 00:00:02.25\r\nCafé — “quoted”\r\n"
    doc = parse_srt(text)
    assert doc.cues[0].start_ms == 500
    assert doc.cues[0].end_ms == 2250
    assert doc.cues[0].text == "Café — “quoted”"


def test_missing_blank_line_and_index():
    text = "00:00:01,000 --> 00:00:02,000\nA.\n2\n00:00:02,000 --> 00:00:03,000\nB."
    doc = parse_srt(text)
    assert [c.text for c in doc.cues] == ["A.", "B."]


def test_issues_overlap_invalid_order():
    text = ("1\n00:00:05,000 --> 00:00:04,000\nbad\n\n"
            "2\n00:00:01,000 --> 00:00:03,000\nok\n\n"
            "3\n00:00:02,000 --> 00:00:04,000\noverlap\n\n"
            "4\n00:00:01,500 --> 00:00:01,900\nout of order\n")
    doc = parse_srt(text)
    kinds = [i.kind for i in doc.issues]
    assert kinds == ["invalid", "overlap", "order"]
    assert len(doc.valid_cues) == 3


def test_timestamps_never_modified():
    cues = [Cue(1, 1001, 2999, "x."), Cue(2, 3000, 4567, "y.")]
    assert [(c.start_ms, c.end_ms) for c in parse_srt(write_srt(cues)).cues] == [(1001, 2999), (3000, 4567)]


def test_detect_chapters():
    cues = [Cue(1, 0, 1000, "Intro text."), Cue(2, 2000, 3000, "Number 12, Rita Hayworth — The Star."),
            Cue(3, 5000, 6000, "Number eleven: Paul Robeson.")]
    chapters = detect_chapters(cues)
    assert [c.label for c in chapters] == ["ch00", "ch12", "ch11"]
    assert chapters[1].start_ms == 2000
