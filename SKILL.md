---
name: ai-movie-editor
description: Run AI Movie Auto Editor on any machine, act as the zero-cost AI Director over contact sheets (sheet_*.jpg -> answer_*.json), re-render swapped clips with optional voice muxing, or launch the LAN-ready Local Web UI.
---

# AI Movie Auto Editor — Portable Agent Workflow

Use this workflow when the user opens `ai_movie_editor` on any machine (with Antigravity, Codex CLI, Claude Code, or Gemini CLI) to edit, review, rerank, or render videos.

## 1. Choosing the right editing mode (`--mode`)
- `top15` *(default)*: Dynamic documentary/listicle pacing (1.5–4.5 s), soft face balance, shot-size rhythm (`CU`/`MS`/`WS`), micro-zoom on static shots.
- `review`: Fast-paced movie recap/review (1.4–4.8 s), **chronological plot alignment** (`monotonic_weight`), optional sidecar `.srt` matching.
- `cinematic`: Emotional video essay pacing (2.4–6.0 s), strong motion & framing arcs, micro-zoom.
- `classic`: Legacy 3–5 s documentary settings.

## 2. Acting as AI Director (Zero-Cost Visual Rerank)
When the user asks you to improve clip matching or run AI Director:
1. Run `rerank` (or `run --vlm manual`) to generate contact sheets (`<out>/vlm/sheet_XXX.jpg`) + prompts (`prompt_XXX.txt`):
   ```powershell
   .venv\Scripts\python -m movie_editor rerank --out "<OUT>" --movies "<MOVIES>" --library "<LIB>" --mode top15 --vlm manual --vlm-scope smart
   ```
   *(Exit code `3` is expected and means contact sheets are ready for review.)*
2. Inspect every `<out>/vlm/sheet_XXX.jpg` directly using your image-reading tool alongside `<out>/vlm/prompt_XXX.txt`.
3. For each sheet, write `<out>/vlm/answer_XXX.json`:
   ```json
   {"picks": [{"row": "R1", "choice": 2, "reason": "short <=12 words reason"}]}
   ```
   - `choice`: `1..N` (`1*` = keep current; `2..N` = swap to that tile; `0` = reject all options).
   - Prioritize literal action/setting/emotion matching the spoken narration, accurate actor identity, and framing variety (`CU`/`MS`/`WS`).
4. Apply answers, incrementally re-render only swapped clips, and optionally mux voice (`--mux-voice`):
   ```powershell
   .venv\Scripts\python -m movie_editor rerank --out "<OUT>" --movies "<MOVIES>" --library "<LIB>" --mode top15 --vlm manual --vlm-scope smart --render --mux-voice "<VOICE.wav>"
   ```

## 3. Alternative Automated VLM Backends
- **Gemini API:** `--vlm gemini --vlm-model gemini-2.5-flash` (reads `GEMINI_API_KEY` from `.env`).
- **Local / LAN Ollama:** `--vlm ollama --vlm-model qwen2.5vl:7b [--vlm-base-url http://<IP>:11434/v1]`.
- **Agent CLI (`--vlm cli`):** `--vlm cli --vlm-cmd codex` (or `claude`, `gemini-cli`, or custom template with `{image}` / `{prompt}`).

## 4. Launching the Portable Web UI
- Local only: `start_ui.bat` (or `run.bat ui --project "<OUT>"`)
- Shared on LAN for other machines to review/swap clips in browser:
  `run.bat ui --host 0.0.0.0 --port 8765 --library "<LIB>"`

## 5. Cinematic Memorial Documentary (`movie_editor.memorial`)
- Use `parse_memorial_script()` & `export_abc_outputs()` for A/B/C bundles (`[NARRATOR]`, `[MOVIE DIALOGUE INSERT]`, `[ARCHIVE INTERVIEW INSERT]`, `[CINEMATIC PAUSE]`, `[TRANSITION]`).
- **Strict Rules:**
  - Always index real audio transcripts directly with `index_source_transcripts()` (`faster-whisper` word timestamps ±20ms) — never rely on external `.vtt` downloads.
  - Use **L-Cut / J-Cut** via `audio_source_path` + `audio_source_start_ms` on `TimelineClip` while choosing strictly **non-lip-flap visuals** underneath narrator or cross-scene voiceover.
  - Mix 4 layers via `assemble_memorial_audio()`, leaving `[CINEMATIC PAUSE]` subtitle-free and raising BGM gently.

## 6. Cinema Tribute Engine & CapCut PC 3-Stem Pack (`movie_editor.tribute`, Kịch bản B)
- See full spec in `docs/CINEMA_TRIBUTE_ENGINE.md` and starter blueprint in `projects/AME_caine_003_blueprint/`.
- Always enforce **`min_width=1920`** (native Full HD / 4K sources only) in `match_broll_to_beat_slots()` and source fetching (`bestvideo[width>=1920]+bestaudio`).
- Workflow: `compose_multi_song_score()` -> `analyze_music_beats()` -> `index_film_shots()` -> `quantize_cuts_to_beats()` -> `match_broll_to_beat_slots(..., min_width=1920, avoid_lip_flap=True)` -> `export_capcut_pack(..., look="teal_amber", scope_239=True)` producing `video_clips/` + `audio_stems/` (`01_stem_dialogue.wav`, `02_stem_music.wav`, `03_stem_sfx.wav`).
