---
name: docu-studio
description: Agentic documentary video production workflow that researches facts, writes Golden-Glamour-style scripts, builds a Core Video Pool (~80% movie B-roll + ~20% archival photos) with Vision QA, and exports multi-layer projects directly into CapCut Desktop.
---

# Docu-Studio Agentic Workflow (v0.2 — Pool-First Movie B-Roll)

Use this skill whenever the user wants to create a documentary / cinema-secrets style video (30 min or shorter) and export all 9 layers directly into **CapCut Desktop**.

## Production Style Blueprint (Target Format)
1. **Intro Hook (0:00–0:33):** Rapid, intriguing visual hook with iconic film moments.
2. **Zooming Yellow Title Card (~0:30–0:33):** Marks transition into Section 1 (`is_title_card: true`).
3. **Numbered Body Sections (14–16 sections):** Spoken `"Number 1, ..."` through `"Number 16, ..."`, each 1.5–2.5 min long (`is_section_start: true` triggers lower-left slide-in header + transition SFX).
4. **80% Moving Footage / 20% Archival Photos:**
   - Default to **moving movie/TV/behind-the-scenes B-roll** (~75–85%), even during narration about contracts, studio notes, or reception.
   - Reserve `archival_photo` (~15–25%) strictly for conventions, public appearances, magazine covers, or off-set historical events.
   - 4:3 / narrow assets automatically get CapCut blurred side pillars; still photos get slow Ken Burns zoom.
   - Global layers: subtle vintage film scratch/grain (`Screen` blend) + outer dark vignette + bottom-right watermark.
   - Orange-yellow **Lower-Third Banner** (`lower_third_label`) whenever a key person or film first appears.

## Step-by-Step Execution

### Phase 1: Research & Verified Fact Sheet
1. Use `search_web` to gather verified historical/production facts, dates, episodes, and behind-the-scenes anecdotes. Save `projects/<slug>/fact_sheet.md`.

### Phase 2: Script, Voiceover & Storyboard JSON
1. Write the narration script (Hook -> Number 1..16 -> Outro) to `projects\<slug>\script.txt`.
2. Generate sample-exact synced `voice.wav` + `script.srt` (or use externally aligned Whisper/ElevenLabs SRT):
   ```powershell
   .venv\Scripts\python -m docu_studio tts projects\<slug> --script projects\<slug>\script.txt
   .venv\Scripts\python -m docu_studio align-srt projects\<slug> --srt projects\<slug>\script.srt --voice projects\<slug>\voice.wav --title "<Video Title>"
   .venv\Scripts\python -m docu_studio plan projects\<slug> --mode heuristic --topic "<Topic Context>"
   ```
   *(Or `--mode gemini` if `GEMINI_API_KEY` is set.)*

### Phase 3: Build Core Video Pool & Scene Catalog (The Secret to High B-Roll Accuracy)
1. Identify 5–10 core episode/scene/featurette/interview queries (or pass `--local-movies D:\Films`):
   ```powershell
   .venv\Scripts\python -m docu_studio pool-build projects\<slug> --max-sources 6 --queries "Episode or scene 1" "Behind the scenes interview"
   ```
2. Inspect `projects\<slug>\pool\sheets\pool_sheet_*.jpg` with `read_file` (or pass `--gemini-tag`):
   - Mark any shot with talking-head YouTubers, burned-in text, or wrong footage as `"clean": false` in `pool/catalog.json`.
   - Enrich clean shots' `"description"` and `"tags"` with what is visibly happening (characters, episode, action).
3. Match storyboard beats to the clean pool (enforcing ~80% video B-roll, zero shot reuse):
   ```powershell
   .venv\Scripts\python -m docu_studio match projects\<slug> --max-photo-share 0.25
   ```

### Phase 4: Fill Archival Photo Beats & Vision Self-QA
1. Run `hunt` only for remaining unmatched or `archival_photo` beats:
   ```powershell
   .venv\Scripts\python -m docu_studio hunt projects\<slug> --no-youtube
   ```
2. Run Vision QA contact sheets and inspect `qa/qa_sheet_*.jpg` before final export:
   ```powershell
   .venv\Scripts\python -m docu_studio qa projects\<slug> --batch-size 8
   ```

### Phase 5: Export Multi-Layer Project to CapCut Desktop
```powershell
.venv\Scripts\python -m docu_studio export-capcut projects\<slug> --register-in-capcut
```
Tell the user to open **CapCut Desktop** — all 9 layers (`V1_MainFootage`, `V2_FilmGrain`, `V3_Vignette`, `V4_Watermark`, `T1_TitlesAndSections`, `T2_LowerThirds`, `A1_Voiceover`, `A2_BackgroundMusic`, `A3_TransitionSFX`) are ready to review and export.
