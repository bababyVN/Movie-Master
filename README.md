# AI Movie Auto Editor

SRT narration + source movies -> numbered, frame-exact 3–5 s MP4 clips (plus `master_video.mp4`) for CapCut.
Local AI (SigLIP 2 search, YuNet/SFace faces), optional LLM script reading (manual paste / OpenRouter /
OpenAI / Ollama). Runtime API cost defaults to 0.

User guide (Vietnamese): [docs/HUONG_DAN.md](docs/HUONG_DAN.md). Plan and architecture: [docs/PLAN.md](docs/PLAN.md).

## Setup (Windows)
Python 3.11+, FFmpeg on PATH, NVIDIA GPU recommended. Run `install.bat`.

## Usage
```
run.bat faces --movies D:\Films                      # name face clusters once (persons.txt)
run.bat run --srt script.srt --movies D:\Films --out F:\Out\video1 --llm manual
```
Pipeline: SRT -> 3–5 s timeline (DP, frame exact) -> library indexing (shots, keyframes, quality, cached) ->
SigLIP embeddings + faces + burned-in subtitle detection -> LLM visual plan -> global assignment
(min-cost matching, strict no repeat, person/film priority, diversity) -> render + per-clip frame verification
-> master concat -> `report.html`, `missing_scenes.csv`, `timeline.csv/json`, `render_report.json`.

## Tests
```
.venv\Scripts\python -m pytest -q
```
Model-dependent tests (`-m ai`) skip automatically if models are missing.

## Known limitations
- Dissolves/wipes are not detected as cuts (hard cuts and fades are).
- Burned-in subtitles are detected and penalised, not removed; use clean sources.
- Face clustering splits one actor into several clusters (name each); purity judged visually, not measured.
- CapCut import of 1000+ separate clips is not verified yet; `master_video.mp4` is the safe path.
- LLM model names for OpenRouter change over time; pass `--llm-model`.
