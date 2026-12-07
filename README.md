# Docu-Studio

Agentic documentary production pipeline designed around the **Antigravity + CapCut Desktop** workflow (targeting the *Cinema Secrets / Golden Glamour Files* documentary style: ~75–85% moving movie/TV B-roll + ~15–25% archival photos, 0ms-drift voice/SRT sync, and multi-layer CapCut v9.x export).

## Architecture

- **`docu_studio/tts.py`**: Sample-exact sentence-by-sentence synthesis (`voice.wav` + 0ms-drift `script.srt`).
- **`docu_studio/srt_aligner.py`**: Groups SRT cues into coherent 3–7s story beats and detects `"Number 1..20"` section headers.
- **`docu_studio/planner.py`**: Enriches beats with `asset_intent` (`movie_clip` | `bts_clip` | `archival_photo`), `search_queries`, and `lower_third_label` (`heuristic` or `gemini` mode).
- **`docu_studio/assets/pool.py`**: **Core Video Pool + Scene Catalog** — downloads focused source videos once, slices clean shots via FFmpeg scene detection, builds `pool_sheet_*.jpg` contact sheets for Vision tagging, and matches beats to ~80% video B-roll with zero shot reuse.
- **`docu_studio/assets/hunter.py` & `media_prep.py`**: Targeted YouTube section fallback, Wikimedia/Wikipedia/Openverse/LoC archival photo search, perceptual-hash (`pHash`) deduplication, and FFmpeg `cropdetect` black-bar removal.
- **`docu_studio/assets/vision_qa.py`**: Extracts 3 probe frames (15%/50%/85%) per clip into `qa_sheet_*.jpg` for Gemini Vision or Antigravity Agent QA.
- **`docu_studio/assets/overlays.py`**: Generates `vignette_1080p.png`, looping `film_scratch_1080p.mp4`, `watermark.png`, and `whoosh_transition.wav`.
- **`docu_studio/capcut/exporter.py`**: Exports 9 separate tracks directly into CapCut Desktop (v9.x) with `Timelines/<id>/draft_content.json`, `draft_meta_info.json`, and `root_meta_info.json` sync, Ken Burns zoom keyframes, blur side pillars, dynamic lower-third banners, audio ducking, and auto-versioning if `.locked`:
  - `V1_MainFootage`, `V2_FilmGrain`, `V3_Vignette`, `V4_Watermark`
  - `T1_TitlesAndSections`, `T2_LowerThirds`
  - `A1_Voiceover`, `A2_BackgroundMusic`, `A3_TransitionSFX`

## Setup on a New Machine

Requires **Python 3.11+**, **FFmpeg / FFprobe** on `PATH`, and **CapCut Desktop** (tested with v9.3.0 on Windows).

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

Open this folder (`docu-studio`) as the **Active Workspace** in Antigravity so `.agent/skills/docu-studio/SKILL.md` is loaded automatically.

## CLI Workflow

```powershell
# 1. Generate 0ms-drift voice.wav + script.srt from script.txt
.venv\Scripts\python -m docu_studio tts projects\my_vid --script projects\my_vid\script.txt

# 2. Align SRT to exact voice duration & enrich beats
.venv\Scripts\python -m docu_studio align-srt projects\my_vid --srt projects\my_vid\script.srt --voice projects\my_vid\voice.wav --title "Cinema Secrets..."
.venv\Scripts\python -m docu_studio plan projects\my_vid --mode heuristic --topic "Topic Context"

# 3. Build Core Video Pool + inspect pool/sheets/pool_sheet_*.jpg + match
.venv\Scripts\python -m docu_studio pool-build projects\my_vid --max-sources 6
.venv\Scripts\python -m docu_studio match projects\my_vid --max-photo-share 0.25

# 4. Fill remaining archival photo beats + run Vision QA sheets
.venv\Scripts\python -m docu_studio hunt projects\my_vid --no-youtube
.venv\Scripts\python -m docu_studio qa projects\my_vid --batch-size 8

# 5. Export 9-layer project to CapCut Desktop
.venv\Scripts\python -m docu_studio export-capcut projects\my_vid --register-in-capcut
```
