from movie_editor.chapters import detect_chapters
from movie_editor.srt import Cue


def _cues(*texts):
    return [Cue(i + 1, i * 3000, i * 3000 + 2500, t) for i, t in enumerate(texts)]


def test_whisper_heading_variants():
    cues = _cues("12.", "Rita Hayworth.", "The star who fought Columbia Pictures in December 1951,",
                 "and the studio released a shortened version that he had never approved, number nine, Orson Welles.",
                 "In 1942 Welles made a film.",
                 "Number 7", "Catherine Hepburn, the actress who engineered her own comeback.",
                 "Number eight, James Cagney, the star who stood up.",
                 "Number one,", "Olivia de Havilland, the woman who changed Hollywood.")
    chapters = detect_chapters(cues)
    assert [(c.number, c.title.split(",")[0].strip(".")) for c in chapters] == [
        (12, "Rita Hayworth"), (9, "Orson Welles"), (7, "Catherine Hepburn"), (8, "James Cagney"), (1, "Olivia de Havilland")]
    assert chapters[0].start_ms == 0
    assert chapters[1].start_ms == cues[4].start_ms  # heading in the second half of the cue: next cue starts it


def test_ordinary_phrases_are_not_chapters():
    cues = _cues("She became the number one box office star.", "Number 3 on the list was not", "decided yet.",
                 "Number 12, Rita Hayworth — The Star.", "Later, number 12, Rita Hayworth again.")
    chapters = detect_chapters(cues)
    assert [c.number for c in chapters] == [0, 12]  # intro + one chapter 12 (the repeat is ignored)
    assert chapters[1].start_ms == cues[3].start_ms
