# AI Movie Auto Editor — Implementation Plan (phương án C)

Input: `script.srt` + movie folder (file names `Title (Year).ext`). Optional: voice file.
Output: `clips/0001_ch12.mp4 …` (3–5 s, 24 fps, 1080p, pillarbox, no audio), `master_video.mp4`,
`timeline.csv/json`, `missing_scenes.csv`, `report.html`.
Runtime API cost default 0 USD (local AI + manual LLM paste). Optional OpenRouter / Ollama.

## Pipeline

```
SRT ──► [script] LLM visual plan (chapters, beats, persons, films, visual queries, needs_archival)
Movies ─► [index] fingerprint → shots → keyframes → quality → SigLIP embeddings → faces  (cached per film)
                    └► [faces] user names face clusters once per actor (cross-film suggestions)
Plan + Library ─► [timeline] 3–5 s clips (DONE, M1)
               ─► [match] candidates per clip → global assignment (no repeat) → diversity repair
               ─► [render] frame-exact clips + verify + master (DONE, M1)
               ─► [report] report.html, missing_scenes.csv
```

## Milestones

| M | Scope | Acceptance | Dev budget (est.) |
|---|---|---|---|
| M1 ✅ | SRT, DP segmentation, render, verify, resume, master | 1098 clips, 0 frame drift, measured 11 min | ~10–12 USD (spent, est.) |
| M2 | Library DB + indexing: fingerprint, shot detection, keyframes, quality flags, resume | Real film indexed; shot boundaries spot-checked; re-import = cache hit; index time measured | ~8–10 USD |
| M3a | AI: SigLIP 2 embeddings, text search, faces (YuNet+SFace) + clustering + naming workflow | Search "woman singing on stage" returns sensible top-10 on Mae West film; face clusters reviewable | ~8–10 USD |
| M3b | Script LLM plan (manual / ollama / openrouter), matcher + global allocation + anti-repeat + diversity, missing report, report.html | Rita chapter end to end; user scores top picks; strict no-repeat proven by tests | ~10–12 USD |
| M4 | Real project test, tuning, install.bat / run.bat, user guide | User runs a full video unaided; CapCut workflow verified | ~5–6 USD |
| | **Total** | | **~41–50 USD** (+ reserve) |

Stop after every milestone: report results, cost estimate, git checkpoint, wait for approval.

## Technical decisions

- **Shot detection**: PySceneDetect AdaptiveDetector on a downscaled single decode pass; benchmark against
  TransNetV2 only if fades/dissolves are missed badly. Boundaries stored as source milliseconds (VFR safe).
- **Keyframes**: 20/50/80 % of each shot (+1 per extra 6 s for long shots), JPEG 384 px, extracted in the same pass.
- **Quality flags**: black, very dark, blur (Laplacian), title/credit (text-heavy + start/end of film), very short shot.
- **Embeddings**: SigLIP 2 so400m fp16 on GPU (CPU fallback). Stored as `.npy` (float16) per source; search
  is a NumPy matmul (no FAISS).
- **Faces**: OpenCV YuNet detector + SFace recognizer (Apache-2.0, usable for monetized channel). Per-film
  clustering, user names clusters in `faces/<film>/` contact sheets + `persons.txt`; cross-film suggestions
  by embedding similarity. Identity is never inferred from the script.
- **LLM**: one OpenAI-compatible client (OpenRouter, Ollama, OpenAI) + manual mode (prompt file → paste answer
  file). Output validated JSON; cached by script hash + model. Split per chapter.
- **Matching**: hard filters (quality, required film, archival flag, unused) → score = relevance (SigLIP) +
  person bonus + film bonus + small shot-type/mood terms → global assignment via sparse min-cost bipartite
  matching (scipy) → local swap pass for neighbour diversity (same film within N minutes, near-duplicate
  pHash/embedding). Top-5 alternatives kept per clip. Clips may span a source cut but prefer inside one shot.
- **Storage**: `library/library.sqlite` (sources, shots, keyframes, faces, persons, schema_version) +
  `library/sources/<id>/` (thumbs, embeddings.npy, faces.npy). Cache key = fingerprint + pipeline version.
  Fingerprint = size + duration + hash of sampled byte blocks (fast for 4 GB files).

## Repository layout

```
movie_editor/
  timebase.py srt.py chapters.py segmentation.py timeline.py media.py render.py cli.py   (M1, stable)
  allocation.py            temporary spread allocator (replaced by match/ in M3b)
  library/   db.py fingerprint.py                                 (M2)
  indexing/  shots.py keyframes.py quality.py pipeline.py          (M2)
  ai/        embedder.py faces.py                                  (M3a)
  script/    llm_client.py prompts.py visual_plan.py               (M3b)
  match/     candidates.py assign.py diversity.py                  (M3b)
  report/    html_report.py missing.py                             (M3b)
tests/  unit + media integration (synthetic ffmpeg videos)
docs/   PLAN.md
```

## Work assignment

Lead (main session) owns architecture, `cli.py`, data contracts, integration, review, git commits, and all
user communication. Subagents get a self-contained brief; max 2 running in parallel; they only touch their
own folders.

| Agent | Milestone | Owns (may edit) | Must not edit |
|---|---|---|---|
| Lead | all | `cli.py`, `docs/`, integration glue, review | — |
| Indexing engineer | M2 | `library/`, `indexing/`, `tests/test_indexing*.py` | M1 modules |
| AI engineer | M3a | `ai/`, `tests/test_ai*.py`, benchmark script | M1, M2 modules (read only) |
| Script & matching engineer | M3b | `script/`, `match/`, `report/`, their tests | M1, M2, M3a modules |

Parallelism: M2 indexing and the M3a AI spike (SigLIP search on keyframes extracted with plain ffmpeg)
can run in parallel; M3b starts after both contracts are merged. QA is not a separate agent: each agent
delivers tests and real run output; the lead re-runs the full suite before every commit.

Every brief contains: goal, files allowed, interfaces to honour, acceptance criteria, test commands,
token budget hint. Every report back contains: what was done, files changed, tests run with real output,
open issues, limitations, UNVERIFIED items.

## Data contracts (M2/M3)

```python
Source(id, path, fingerprint, title, year, duration_ms, fps, width, height, index_version, status)
Shot(id, source_id, start_ms, end_ms, flags: set[str], quality: float, motion: float, scene_group: int)
Keyframe(id, shot_id, t_ms, thumb_path, emb_row)          # emb_row -> sources/<id>/embeddings.npy
Face(id, keyframe_id, bbox, emb_row, cluster_id)          # emb_row -> sources/<id>/faces.npy
Person(id, name); FaceCluster(id, source_id, person_id | None)

Beat(id, chapter, start_ms, end_ms, text, persons[], films[], queries[], mood, shot_type, needs_archival)
Candidate(source_id, start_ms, shot_id, score, reasons{})  # per timeline clip, top-K kept
```

## Hardware / environment

Windows 10, Ryzen 9 5900X, 32 GB RAM, RTX 3070 8 GB, Python 3.12, FFmpeg 8.1.1.
New dependencies from M2: `opencv-python`, `numpy`, `scenedetect`; M3a: `torch` (CUDA, ~2.5 GB),
`transformers`, `scipy`. Library + cache on drive F (≈60 GB free).
