# AI Movie Auto Editor

SRT + source movies -> numbered, frame-exact 3–5 s MP4 clips for CapCut, plus `master_video.mp4`.

Milestone 1 status: timeline, render and verification work. Footage selection is a temporary
spread allocator (no AI yet).

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```
FFmpeg and ffprobe must be on PATH.

## Usage

```
.venv\Scripts\python -m movie_editor run --srt script.srt --sources "D:\Films" --out "F:\Output\project1" --tail-ms 2000
```
Options: `--fps 24`, `--resolution 1920x1080`, `--min-sec 3 --max-sec 5`, `--voice voice.wav` (exact length
from audio), `--workers 6`, `--crf 18`.
Re-running the same command resumes: clips already rendered and verified are skipped. `plan` only builds
`timeline.json`; `render --out DIR` renders an existing plan.

Output: `clips/0001_ch12.mp4 ...`, `master_video.mp4`, `timeline.json`, `timeline.csv`, `render_report.json`,
`srt_report.json`.

## CapCut

Project at the same FPS (24). Import `clips/`, sort by name, add to the timeline in order, no auto transitions.
Put the voice at 00:00. Or simply use `master_video.mp4` at 00:00.

## Tests

```
.venv\Scripts\python -m pytest -q
```
