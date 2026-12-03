# AI Movie Auto Editor

SRT narration + source movies -> numbered, frame-exact MP4 clips (plus `master_video.mp4` and optional `master_with_voice.mp4`) for CapCut.
Local AI (SigLIP 2 search, YuNet/SFace faces), multi-mode pacing (`top15`, `review`, `cinematic`, `classic`), AI Director contact-sheet reranking (`manual` / Antigravity / `gemini` / `ollama` / `cli`), and a LAN-ready Local Web UI.

User guide (Vietnamese): [docs/HUONG_DAN.md](docs/HUONG_DAN.md). Plan and architecture: [docs/PLAN.md](docs/PLAN.md). Agent skill: [SKILL.md](SKILL.md).
Cinema Tribute & Memorial Documentary Engine: [docs/CINEMA_TRIBUTE_ENGINE.md](docs/CINEMA_TRIBUTE_ENGINE.md) | Cross-Machine Handoff Blueprint: [projects/AME_caine_003_blueprint/HANDOFF_NEXT_MACHINE.md](projects/AME_caine_003_blueprint/HANDOFF_NEXT_MACHINE.md).

## Setup (Windows)
Python 3.11+, FFmpeg on PATH, NVIDIA GPU recommended. Run `install.bat`.

## Usage
```
start_ui.bat                                            # Local Web UI (review, click-to-swap, run jobs, faces)
run.bat ui --host 0.0.0.0 --port 8765                   # Share Web UI on LAN for other machines
run.bat faces --movies D:\Films                         # name face clusters once (persons.txt)
run.bat run --mode top15 --srt script.srt --movies D:\Films --out F:\Out\video1 --llm manual --vlm manual
run.bat rerank --out F:\Out\video1 --movies D:\Films --vlm gemini --render --mux-voice voice.wav
```
Modes: `top15` (1.5–4.5s dynamic documentary, default), `review` (1.4–4.8s chronological movie review), `cinematic` (2.4–6.0s essay), `classic` (legacy 3–5s).
VLM backends (`--vlm`): `none`, `manual` (contact sheets for Antigravity/web chat), `gemini`, `ollama` (local or LAN `--vlm-base-url`), `openrouter`, `openai`, `cli` (`--vlm-cmd codex|claude|gemini-cli`).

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
