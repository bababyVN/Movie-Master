from pathlib import Path

from docu_studio.srt_aligner import cues_to_beats, parse_srt
from docu_studio.tts import probe_audio_duration_ms, split_script_lines, synthesize_synced_windows


def test_split_script_lines():
    text = "In 1964, nobody believed it. Executives wanted him gone!\nNumber one, the conversation that changed television."
    lines = split_script_lines(text)
    assert len(lines) == 3
    assert lines[2].startswith("Number one")


def test_synthesize_synced_windows_zero_drift(tmp_path: Path):
    lines = [
        "In 1964, nobody at NBC believed Spock would work.",
        "Number one, the conversation that changed television.",
    ]
    wav_path, srt_path, total_ms = synthesize_synced_windows(
        lines,
        tmp_path / "voice.wav",
        tmp_path / "script.srt",
        rate=1,
        sentence_gap_ms=300,
        section_gap_ms=700,
        tail_pad_ms=400,
    )
    assert wav_path.is_file() and srt_path.is_file()
    measured_ms = probe_audio_duration_ms(wav_path)
    assert abs(measured_ms - total_ms) <= 5

    cues = parse_srt(srt_path)
    assert len(cues) == 2
    assert cues[0].start_ms == 0
    assert cues[1].start_ms - cues[0].end_ms == 700
    beats = cues_to_beats(cues, total_duration_ms=measured_ms)
    assert beats[-1].end_ms == measured_ms
    assert beats[1].is_section_start is True
