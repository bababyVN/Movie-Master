"""Command line entry point.

  movie-editor run    --srt script.srt --movies FOLDER_OR_FILES --out OUT [--llm manual|none|openrouter|ollama|openai]
  movie-editor index  --movies ...                      analyse films once (cached in the library)
  movie-editor faces  --movies ...                      write face cluster sheets + persons.txt to name people
  movie-editor faces  --apply persons.txt               save the names
  movie-editor search "woman singing on a stage" --movies ...
  movie-editor sources --srt script.srt --movies ROOT --out OUT [--fetch]   list / download the sources the script needs
  movie-editor plan / render                            timeline only / render an existing timeline.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .media import MediaToolError, collect_sources, probe_audio_seconds, probe_source
from .modes import DEFAULT_MODE, MODE_NAMES, get_mode
from .render import RenderSettings, concat_master, render_timeline
from .srt import load_srt
from .timebase import fps_to_str, ms_to_frame, parse_fps, seconds_to_frame
from .timeline import Timeline, atomic_write_text, build_timeline

REPO_DIR = Path(__file__).resolve().parents[1]
EXIT_NEEDS_USER = 3


def default_library() -> Path:
    return Path(os.environ.get("AME_LIBRARY") or REPO_DIR.parent / "AME_library")


def _parse_resolution(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


# ------------------------------------------------------------------ argument groups
def _add_out(p):
    p.add_argument("--out", required=True, type=Path, help="output project folder")


def _add_library(p):
    p.add_argument("--library", type=Path, default=default_library(), help="analysed film library (shared by projects)")
    p.add_argument("--index-workers", type=int, default=2)


def _add_movies(p, required=True):
    p.add_argument("--movies", "--sources", dest="movies", nargs="+", required=required, default=[],
                   help="movie files or folders (name files like 'Gilda (1946).mkv')")


def _add_plan_args(p):
    p.add_argument("--mode", default=DEFAULT_MODE, choices=MODE_NAMES,
                   help="editing style: top15 (fast documentary, default), review (1.4-4.8s chronological movie review), "
                        "cinematic (emotional essay), classic (legacy 3-5s)")
    p.add_argument("--srt", required=True, type=Path)
    p.add_argument("--voice", type=Path, help="optional voice file; defines exact total length")
    p.add_argument("--tail-ms", type=int, default=0, help="extra footage after the last subtitle (no voice)")
    p.add_argument("--fps", default="24")
    p.add_argument("--resolution", default="1920x1080")
    p.add_argument("--min-sec", type=float, default=None, help="override minimum clip duration in seconds")
    p.add_argument("--max-sec", type=float, default=None, help="override maximum clip duration in seconds")


def _add_render_args(p):
    p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 8) // 4))
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--no-master", action="store_true")
    p.add_argument("--mux-voice", type=Path, default=None,
                   help="optional audio file to mux into master_with_voice.mp4 after master concat")
    p.add_argument("--burn-subs", type=Path, default=None,
                   help="optional .srt or .ass file to burn into master_subtitled.mp4")


def default_browser_profile() -> Path:
    return Path(os.environ.get("AME_BROWSER_PROFILE") or REPO_DIR.parent / "AME_browser")


def _add_web_args(p):
    p.add_argument("--web-site", default="chatgpt", choices=["chatgpt", "gemini", "claude"],
                   help="chat website used by --llm web")
    p.add_argument("--browser-profile", type=Path, default=default_browser_profile(),
                   help="browser profile that keeps your chat login")


def _add_llm_args(p):
    p.add_argument("--llm", default="manual",
                   choices=["manual", "web", "none", "gemini", "openrouter", "ollama", "openai"],
                   help="who reads the script: manual = you paste prompts into any chat AI (free); "
                        "web = sent automatically to ChatGPT/Gemini/Claude in your browser (experimental)")
    _add_web_args(p)
    p.add_argument("--llm-model", default=None, help="e.g. gemini-2.5-flash, anthropic/claude-sonnet-4.5, qwen3:8b")
    p.add_argument("--llm-budget", type=float, default=1.0, help="max USD spent on LLM calls per run")
    p.add_argument("--replan", action="store_true", help="ignore an existing visual_plan.json")


def _add_vlm_args(p, default_vlm: str = "none"):
    p.add_argument("--vlm", default=default_vlm,
                   choices=["none", "manual", "gemini", "openrouter", "openai", "ollama", "cli"],
                   help="AI Director contact-sheet reranker (none | manual | gemini | openrouter | openai | ollama | cli)")
    p.add_argument("--vlm-model", default=None, help="vision model override (e.g. gemini-2.5-flash, qwen2.5vl:7b)")
    p.add_argument("--vlm-cmd", default="codex",
                   help="for --vlm cli: preset (codex | claude | gemini-cli) or custom command with {image} / {prompt}")
    p.add_argument("--vlm-base-url", default=None,
                   help="optional OpenAI-compatible base URL for VLM (e.g. LAN Ollama http://192.168.1.50:11434/v1)")
    p.add_argument("--vlm-scope", default="smart", choices=["smart", "all", "low"],
                   help="which clips to review: smart (openings + uncertain, default), all, or low")
    p.add_argument("--vlm-budget", type=float, default=1.0, help="max USD spent on VLM reranking per run")
    p.add_argument("--vlm-batch", type=int, default=5, help="clips per contact sheet image")
    p.add_argument("--vlm-candidates", type=int, default=6, help="candidate shots per clip on the sheet")


# ------------------------------------------------------------------ helpers
def build_plan_timeline(args) -> Timeline:
    profile = get_mode(getattr(args, "mode", DEFAULT_MODE))
    print(f"mode: {profile.name} - {profile.description}")
    fps = parse_fps(args.fps)
    width, height = _parse_resolution(args.resolution)
    doc = load_srt(args.srt)
    if not doc.valid_cues:
        raise SystemExit(f"no valid subtitles in {args.srt}")
    counts = Counter(i.kind for i in doc.issues)
    print(f"srt: {len(doc.cues)} cues, end {doc.end_ms / 1000:.3f}s, issues {dict(counts) or 'none'}")
    if args.voice:
        seconds, exact = probe_audio_seconds(args.voice)
        total_frames = seconds_to_frame(seconds, fps)
        print(f"voice: {float(seconds):.3f}s ({'sample exact' if exact else 'container duration'})")
        if seconds * 1000 < doc.end_ms:
            print("warning: voice is shorter than the last subtitle")
    else:
        total_frames = ms_to_frame(doc.end_ms + args.tail_ms, fps)
    config = profile.segmentation
    if args.min_sec is not None or args.max_sec is not None:
        min_ms = int(round(args.min_sec * 1000)) if args.min_sec is not None else config.min_ms
        max_ms = int(round(args.max_sec * 1000)) if args.max_sec is not None else config.max_ms
        if max_ms < min_ms:
            max_ms = min_ms
        mid = (min_ms + max_ms) // 2
        span = max(250, (max_ms - min_ms) // 4)
        config = replace(config, min_ms=min_ms, max_ms=max_ms,
                         pref_low_ms=max(min_ms, mid - span), pref_high_ms=min(max_ms, mid + span))
    timeline = build_timeline(doc, fps, total_frames, width, height, config, str(args.srt))
    lengths = [c.frames for c in timeline.clips]
    print(f"timeline: {len(lengths)} clips, {total_frames} frames @ {fps_to_str(fps)}, "
          f"{min(lengths) / fps:.2f}-{max(lengths) / fps:.2f}s (avg {sum(lengths) / len(lengths) / fps:.2f}s)")
    for w in timeline.warnings:
        print(f"warning: {w}")
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out / "srt_report.json", json.dumps(
        [{"kind": i.kind, "cue": i.cue_index, "message": i.message} for i in doc.issues], indent=1))
    timeline._doc = doc  # type: ignore[attr-defined]
    return timeline


def prepare_library(args, with_faces: bool = True) -> tuple[object, list[int]]:
    from .indexing.pipeline import index_sources
    from .library import Library
    from .stages import run_ai_stages

    movies = collect_sources(args.movies)
    if not movies:
        raise SystemExit("no movie files found")
    t0 = time.perf_counter()
    results = index_sources(movies, args.library, workers=args.index_workers,
                            progress=lambda m: print(f"index: {m}"))
    ids = [r.source_id for r in results if r.status != "failed" and r.source_id is not None]
    for r in results:
        if r.status == "failed":
            print(f"index: FAILED {r.path}: {r.error}")
    lib = Library.open(args.library)
    embedder = analyzer = None
    from .ai.embedder import SiglipEmbedder
    from .ai.models import ensure_hf_home
    ensure_hf_home()
    embedder = SiglipEmbedder()
    if with_faces:
        from .ai.faces import FaceAnalyzer
        analyzer = FaceAnalyzer()
    run_ai_stages(lib, ids, progress=lambda m: print(f"analyse: {m}"), embedder=embedder, analyzer=analyzer)
    from .media import is_image
    photos = sum(1 for r in results if r.source_id in ids and is_image(r.path))
    print(f"library: {len(ids) - photos} films and {photos} photos ready ({time.perf_counter() - t0:.0f}s)")
    lib._embedder = embedder  # type: ignore[attr-defined]  reused for text queries
    return lib, ids


def make_llm_client(args, cache_dir: Path):
    if args.llm in ("manual", "none", "web"):
        return None
    from .script.llm_client import ChatClient, load_dotenv
    load_dotenv(REPO_DIR / ".env")
    defaults = {
        "gemini": "gemini-2.5-flash",
        "openrouter": "google/gemini-2.5-flash",
        "openai": "gpt-4.1-mini",
        "ollama": "qwen3:8b",
    }
    return ChatClient(args.llm, args.llm_model or defaults[args.llm], cache_dir, max_cost_usd=args.llm_budget)


def make_vlm_client(args, cache_dir: Path):
    if args.vlm in ("none", "manual"):
        return None
    if args.vlm == "cli":
        from .match.vlm_rerank import CliVisionClient
        return CliVisionClient(getattr(args, "vlm_cmd", "codex"), cache_dir)
    from .script.llm_client import ChatClient, load_dotenv
    load_dotenv(REPO_DIR / ".env")
    defaults = {
        "gemini": "gemini-2.5-flash",
        "openrouter": "google/gemini-2.5-flash",
        "openai": "gpt-4.1-mini",
        "ollama": "qwen2.5vl:7b",
    }
    return ChatClient(
        args.vlm,
        args.vlm_model or defaults[args.vlm],
        cache_dir,
        max_cost_usd=args.vlm_budget,
        base_url=getattr(args, "vlm_base_url", None),
    )


def _thumb_for_shot(extras):
    def resolve(shot_id: int, target_ms: int):
        options = extras.thumbs.get(shot_id)
        if not options:
            return None
        return min(options, key=lambda o: abs(o[0] - target_ms))[1]
    return resolve


def _print_edit_notices(timeline: Timeline, beats, out_dir: Path, extras, pool=None) -> None:
    from .report.html_report import write_edit_notices
    notice_path, notices = write_edit_notices(
        timeline, beats, out_dir,
        subtitle_shots=getattr(extras, "subtitle_shots", None),
        pool_shots=getattr(pool, "shots", None),
    )
    if notices:
        print(f"edit notice: {len(notices)} clip(s) flagged for review -> {notice_path.name}")
        for n in notices[:8]:
            print(f"  - {n['clip']} @ {n['start']} [{', '.join(n['reasons'])}]: {n['query'] or n['narration'][:50]}")
        if len(notices) > 8:
            print(f"  ... and {len(notices) - 8} more in {notice_path.name}")


def _run_vlm_rerank(args, assigner, extras, timeline: Timeline, beats) -> bool:
    """Run VLM contact-sheet reranker if enabled. Returns True when waiting for manual user answers."""
    from .match.vlm_rerank import RerankConfig, rerank_timeline
    from .report.html_report import write_missing, write_report
    from .stages import thumb_resolver

    if getattr(args, "vlm", "none") == "none":
        return False
    cfg = RerankConfig(scope=args.vlm_scope, batch_size=args.vlm_batch, num_candidates=args.vlm_candidates)
    vlm_client = make_vlm_client(args, args.out / "vlm" / "cache")
    t0 = time.perf_counter()
    vstats = rerank_timeline(assigner, _thumb_for_shot(extras), args.vlm, args.out / "vlm",
                             client=vlm_client, config=cfg)
    for w in vstats.warnings:
        print(f"vlm warning: {w}")
    print(f"vlm: reviewed {vstats.selected_clips} clips in {vstats.batches_total} sheet(s) -> "
          f"{vstats.swapped} swapped, {vstats.kept} kept, {vstats.rejected} rejected, {vstats.skipped} skipped "
          f"({time.perf_counter() - t0:.1f}s)")
    if vlm_client:
        u = vlm_client.usage
        print(f"vlm api: {u.calls} calls ({u.cached} cached), "
              f"{u.prompt_tokens}+{u.completion_tokens} tokens, ${u.cost_usd:.4f}")
    timeline.save(args.out)
    write_report(timeline, beats, args.out, thumb_resolver(extras, timeline.fps))
    write_missing(timeline, beats, args.out)
    if not vstats.pending_sheets:
        _print_edit_notices(timeline, beats, args.out, extras, assigner.pool)
    if vstats.pending_sheets:
        print("\nACTION NEEDED: AI Director contact sheets generated for manual review (free).")
        print("For each sheet below, upload sheet_XXX.jpg + paste prompt_XXX.txt into Gemini/ChatGPT,")
        print("and save the JSON reply into the matching answer_XXX.json file, then re-run the same command:")
        for sp in vstats.pending_sheets:
            print(f"  {sp}  ->  {sp.with_name(sp.name.replace('sheet_', 'answer_').replace('.jpg', '.json'))}")
        return True
    return False


# ------------------------------------------------------------------ commands
def cmd_run(args) -> int:
    from .chapters import detect_chapters
    from .match.assign import Assigner
    from .report.html_report import write_missing, write_report
    from .script.visual_plan import FilmInfo, build_visual_plan, load_plan, save_plan
    from .stages import build_pool, thumb_resolver

    profile = get_mode(getattr(args, "mode", DEFAULT_MODE))
    timeline = build_plan_timeline(args)
    doc = timeline._doc  # type: ignore[attr-defined]
    lib, ids = prepare_library(args)

    from .folders import apply_folder_locks, parse_folder, source_folder
    films, known = [], set()
    from .media import is_image
    from .stages import person_names, photo_sidecar
    names = person_names(lib)
    folder_of: dict[int, str | None] = {}
    photo_count = 0
    for sid in ids:
        src = lib.get_source(sid)
        folder_of[sid] = source_folder(src.path, args.movies)
        if is_image(src.path):  # photos are gap fillers, not films: only their people are told to the AI
            photo_count += 1
            known.update(p for p in photo_sidecar(src.path).get("persons", []) if isinstance(p, str))
            continue
        people = sorted({names[f.cluster_id] for f in lib.get_faces(sid) if f.cluster_id in names})
        known.update(people)
        films.append(FilmInfo(src.title, src.year, people))
    if photo_count:
        print(f"photos: {photo_count} (used only where footage is missing, at most 10% of the clips)")

    plan_path = args.out / "visual_plan.json"
    if plan_path.exists() and not args.replan:
        beats = load_plan(plan_path)
        print(f"plan: reusing {plan_path.name} ({len(beats)} beats; use --replan to rebuild)")
    else:
        client = make_llm_client(args, args.out / "llm" / "cache")
        web_client = None
        if args.llm == "web":
            from .script.web_chat import WebChatClient
            web_client = WebChatClient(args.web_site, args.browser_profile)
        try:
            result = build_visual_plan(doc.valid_cues, detect_chapters(doc.valid_cues), films, args.llm,
                                       args.out / "llm", client, sorted(known), web_client=web_client,
                                       system_prompt=profile.system_prompt)
        finally:
            if web_client is not None:
                web_client.close()
        if web_client is not None and web_client.calls:
            print(f"web: {web_client.calls} prompts answered by {web_client.site.name}")
        if result.pending_prompts:
            for w in result.warnings:
                print(f"plan warning: {w}")
            print("\nACTION NEEDED: the script must be read by an AI chat (free).")
            print(f"For each file below: open it, copy everything into ChatGPT / Claude / Gemini, and paste the JSON")
            print("answer into the matching answer_*.json file in the same folder. Then run the same command again.")
            for p in result.pending_prompts:
                print(f"  {p}")
            return EXIT_NEEDS_USER
        beats = result.beats
        for w in result.warnings:
            print(f"plan warning: {w}")
        save_plan(beats, plan_path)
        if client:
            u = client.usage
            print(f"llm: {u.calls} calls ({u.cached} cached), {u.prompt_tokens}+{u.completion_tokens} tokens, ${u.cost_usd:.4f}")
        print(f"plan: {len(beats)} beats saved to {plan_path.name} (edit it and re-run to adjust)")

    groups = [parse_folder(name) for name in sorted({f for f in folder_of.values() if f})]
    if groups:
        for line in apply_folder_locks(beats, detect_chapters(doc.valid_cues), groups):
            print(f"folders: {line}")
    pool, extras = build_pool(lib, ids, folder_of, {p.lower() for b in beats for p in b.persons})
    from .stages import flag_title_cards
    cards = flag_title_cards(pool, lib._embedder.embed_texts)  # type: ignore[attr-defined]
    blank = sum(1 for s in pool.shots if "blank" in s.flags)
    print(f"pool: skipping {cards} shots with title cards / on-screen text and {blank} blank shots")
    print(f"pool: {len(pool.shots)} shots, {pool.embeddings.shape[0]} keyframes, "
          f"{len(pool.labeled_persons)} named people")
    t0 = time.perf_counter()
    assigner = Assigner(timeline, beats, pool, lib._embedder.embed_texts, config=profile.match)  # type: ignore[attr-defined]
    stats = assigner.run()
    mz = sum(1 for c in timeline.clips if c.micro_zoom)
    sizes = Counter(s.shot_size for s in pool.shots)
    print(f"pool shot sizes: {dict(sizes)}")
    print(f"match: {stats.assigned} assigned ({stats.photos} photos, {mz} micro-zoom), "
          f"{stats.low_confidence} low confidence, {stats.placeholders} missing ({time.perf_counter() - t0:.1f}s)")
    if groups:
        path_folder = {lib.get_source(sid).path: f for sid, f in folder_of.items()}
        beat_by_id = {b.beat_id: b for b in beats}
        inside = shared = outside = 0
        for clip in timeline.clips:
            beat = beat_by_id.get(clip.beat_id)
            if clip.status != "assigned" or not beat or not beat.folders:
                continue
            folder = path_folder.get(clip.source_path)
            if folder in beat.folders:
                inside += 1
            elif folder and folder.startswith("_"):
                shared += 1
            else:
                outside += 1
                print(f"  folder fallback: clip {clip.clip_id} ({clip.chapter}) took '{folder}' "
                      f"- not enough footage in {beat.folders}")
        print(f"folders: {inside} clips from the chapter's folder, {shared} from shared folders, {outside} from other folders")
    for chapter, c in stats.per_chapter.items():
        if c["missing"] or c["low"] > c["clips"] // 3:
            print(f"  {chapter}: {c['clips']} clips, {c['missing']} missing, {c['low']} low confidence")
    timeline.save(args.out)
    write_report(timeline, beats, args.out, thumb_resolver(extras, timeline.fps))
    write_missing(timeline, beats, args.out)
    if _run_vlm_rerank(args, assigner, extras, timeline, beats):
        print(f"report: {args.out / 'report.html'}")
        return EXIT_NEEDS_USER
    if getattr(args, "vlm", "none") == "none":
        _print_edit_notices(timeline, beats, args.out, extras, assigner.pool)
    print(f"report: {args.out / 'report.html'}")
    if args.no_render:
        return 0
    return cmd_render(args, timeline)


def cmd_rerank(args) -> int:
    from .chapters import detect_chapters
    from .folders import apply_folder_locks, parse_folder, source_folder
    from .match.assign import Assigner
    from .script.visual_plan import load_plan
    from .srt import load_srt
    from .stages import build_pool, flag_title_cards

    profile = get_mode(getattr(args, "mode", DEFAULT_MODE))
    timeline = Timeline.load(args.out)
    plan_path = args.out / "visual_plan.json"
    beats = load_plan(plan_path) if plan_path.exists() else []
    lib, ids = prepare_library(args, with_faces=False)
    folder_of = {sid: source_folder(lib.get_source(sid).path, args.movies) for sid in ids}
    groups = [parse_folder(name) for name in sorted({f for f in folder_of.values() if f})]
    if groups and beats:
        srt_path = Path(timeline.srt_path) if timeline.srt_path else None
        chapters = detect_chapters(load_srt(srt_path).valid_cues) if srt_path and srt_path.is_file() else []
        if chapters:
            apply_folder_locks(beats, chapters, groups)
    pool, extras = build_pool(lib, ids, folder_of, {p.lower() for b in beats for p in b.persons})
    flag_title_cards(pool, lib._embedder.embed_texts)  # type: ignore[attr-defined]
    assigner = Assigner(timeline, beats, pool, lib._embedder.embed_texts, config=profile.match)  # type: ignore[attr-defined]
    assigner.hydrate_from_timeline()
    if _run_vlm_rerank(args, assigner, extras, timeline, beats):
        print(f"report: {args.out / 'report.html'}")
        return EXIT_NEEDS_USER
    print(f"report: {args.out / 'report.html'}")
    if args.render:
        return cmd_render(args, timeline)
    return 0


def cmd_sources(args) -> int:
    """Script (or visual_plan.json) -> needed sources per chapter/beat -> search & download -> gap fillers."""
    from .chapters import detect_chapters
    from .sources.fetch import (FetchSettings, Http, assign_folders, collect_sources_for, fetch_gap_fillers,
                                save_found, take_stock)
    from .sources.report import write_report
    from .sources.research import load_needs, needs_from_visual_plan, research_chapters, save_needs

    if not args.srt and not args.from_plan:
        raise SystemExit("--srt or --from-plan is required")
    root = Path(args.movies[0])
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "sources_plan.json"
    if args.from_plan:
        needs, beat_needs = needs_from_visual_plan(args.from_plan)
        save_needs(needs, plan_path)
        print(f"sources: built {len(needs)} chapter(s) and {len(beat_needs)} targeted beat need(s) from {args.from_plan}")
    elif plan_path.exists() and not args.replan:
        needs = load_needs(plan_path)
        print(f"sources: reusing {plan_path.name} ({len(needs)} chapters; use --replan to rebuild)")
    else:
        if args.srt.suffix.lower() == ".srt":
            cues = load_srt(args.srt).valid_cues
        else:  # plain script text: timings estimated at 150 words per minute
            from .synthetic import text_to_cues
            cues = text_to_cues(args.srt.read_text(encoding="utf-8"))
        chapters = detect_chapters(cues)
        client = make_llm_client(args, args.out / "llm" / "cache")
        web_client = None
        if args.llm == "web":
            from .script.web_chat import WebChatClient
            web_client = WebChatClient(args.web_site, args.browser_profile)
        try:
            needs, pending, warnings = research_chapters(cues, chapters, args.llm, args.out / "llm", client, web_client)
        finally:
            if web_client is not None:
                web_client.close()
        for w in warnings:
            print(f"sources warning: {w}")
        if pending:
            print("\nACTION NEEDED: paste each prompt below into ChatGPT / Claude / Gemini and save the JSON answer")
            print("into the matching research_answer_*.json file. Then run the same command again.")
            for p in pending:
                print(f"  {p}")
            return EXIT_NEEDS_USER
        save_needs(needs, plan_path)
    assign_folders(needs, root)
    stock = take_stock(root, library_dir=args.library)
    found = {}
    if not args.offline:
        settings = FetchSettings(download=args.fetch, allow_unverified=args.allow_unverified,
                                 photos_per_query=args.photos, max_total_gb=args.max_gb)
        found = collect_sources_for(needs, root, stock, settings, Http())
        if args.fetch:
            stock = take_stock(root, library_dir=args.library)
    if args.youtube_trailers:
        from .sources.fetch import fetch_youtube_trailers
        got = fetch_youtube_trailers(needs, root, stock)
        found.setdefault("youtube", []).extend(got)
        print(f"youtube: {len(got)} trailers downloaded")
        stock = take_stock(root, library_dir=args.library)
    if args.fill_gaps:
        got_gaps = fetch_gap_fillers(needs, root, stock)
        found.setdefault("gap_fillers", []).extend(got_gaps)
        print(f"gap-fill: {len(got_gaps)} extra clips/films/interviews downloaded")
        stock = take_stock(root, library_dir=args.library)
    if found:
        save_found(found, args.out / "sources_found.json")
    report = args.out / "sources_needed.md"
    write_report(needs, stock, found, report, args.fetch or args.youtube_trailers or args.fill_gaps)
    from .sources.report import FOOTAGE_PER_MINUTE
    print(f"{'chapter':<8} {'folder':<32} {'narr':>5} {'need':>6} {'have':>6} {'photos':>6}")
    for n in needs:
        s = stock.get(n.folder)
        have, photos = (s.video_ms, s.photos) if s else (0, 0)
        print(f"{n.label:<8} {n.folder[:32]:<32} {n.narration_ms / 60000:>5.1f} "
              f"{n.narration_ms * FOOTAGE_PER_MINUTE / 60000:>6.1f} {have / 60000:>6.1f} {photos:>6}")
    if found:
        kinds = Counter(f.kind for items in found.values() for f in items)
        ok = Counter(f.kind for items in found.values() for f in items if f.status == "ok")
        got = sum(1 for items in found.values() for f in items if f.file)
        print("found: " + ", ".join(f"{k} {ok[k]}/{v} free" for k, v in kinds.items()) + (f"; {got} downloaded" if args.fetch else ""))
    print(f"report: {report}")
    return 0


def cmd_web_login(args) -> int:
    from .script.web_chat import WebChatClient, WebChatError
    with WebChatClient(args.web_site, args.browser_profile) as client:
        try:
            client._start()
            client.page.goto(client.site.url, wait_until="domcontentloaded")
            print(f"web: log in to {client.site.name} in the browser window if asked ...")
            client._wait_for_input()
            print(f"web: {client.site.name} chat box found - login OK (saved in {args.browser_profile})")
            if args.test:
                answer = client.ask('Answer with JSON only: {"ok": true, "sum": <the value of 2+3>}')
                print(f"web: test answer {answer}")
        except WebChatError as exc:
            print(f"web: {exc}")
            return 1
    return 0


def cmd_index(args) -> int:
    prepare_library(args, with_faces=not args.no_faces)
    return 0


def cmd_faces(args) -> int:
    from .library import Library
    from .stages import apply_person_names, export_face_review
    if args.apply:
        with Library.open(args.library) as lib:
            n = apply_person_names(lib, args.apply)
        print(f"faces: saved {n} cluster names")
        return 0
    if not args.movies:
        raise SystemExit("--movies is required (or --apply persons.txt)")
    lib, ids = prepare_library(args)
    path = export_face_review(lib, ids, args.library / "faces_review")
    print(f"faces: open the pictures in {path.parent} and fill in {path}")
    print(f"then run: movie-editor faces --apply \"{path}\"")
    return 0


def cmd_search(args) -> int:
    import numpy as np
    from .stages import build_pool
    lib, ids = prepare_library(args, with_faces=False)
    pool, extras = build_pool(lib, ids)
    q = lib._embedder.embed_texts([args.query])[0]  # type: ignore[attr-defined]
    sims = pool.embeddings @ q
    best: dict[int, float] = {}
    for i, shot in enumerate(pool.shots):
        if shot.kf_rows and not ({"black", "credits"} & shot.flags):
            best[i] = float(sims[shot.kf_rows].max())
    for i in sorted(best, key=best.get, reverse=True)[:args.top]:
        s = pool.shots[i]
        print(f"{best[i]:.3f}  {s.film_label}  {s.start_ms / 1000:8.1f}s - {s.end_ms / 1000:8.1f}s  "
              f"{','.join(sorted(s.flags)) or ''}  {extras.thumbs[s.shot_id][0][1] if extras.thumbs.get(s.shot_id) else ''}")
    return 0


def cmd_plan(args) -> int:
    timeline = build_plan_timeline(args)
    timeline.save(args.out)
    print(f"saved {args.out / 'timeline.json'}")
    return 0


def cmd_render(args, timeline: Timeline | None = None) -> int:
    timeline = timeline or Timeline.load(args.out)
    if all(c.status == "unassigned" for c in timeline.clips):
        for c in timeline.clips:
            c.status = "placeholder"
    settings = RenderSettings(timeline.fps, timeline.width, timeline.height, args.crf, args.preset)
    report = render_timeline(timeline, args.out, settings, workers=args.workers)
    timeline.save(args.out)
    rendered_frames = sum(c.frames for c in timeline.clips if c.render_status in ("ok", "padded"))
    report["frames_expected"] = timeline.total_frames
    report["frames_rendered_verified"] = rendered_frames
    if not args.no_master and report["failed"] == 0 and report["pending"] == 0:
        print("master: concatenating clips")
        report["master"] = concat_master(timeline, args.out, settings)
        voice_to_mux = getattr(args, "mux_voice", None)
        master_for_subs = args.out / "master_video.mp4"
        if report["master"].get("ok") and voice_to_mux:
            from .render import mux_voice
            out_voice = args.out / "master_with_voice.mp4"
            mux_voice(args.out / "master_video.mp4", Path(voice_to_mux), out_voice)
            report["master_with_voice"] = str(out_voice)
            master_for_subs = out_voice
            print(f"voice mux: {out_voice}")
        subs_path = getattr(args, "burn_subs", None)
        if report["master"].get("ok") and subs_path:
            from .render import burn_subtitles
            out_subs = args.out / "master_subtitled.mp4"
            burn_subtitles(master_for_subs, Path(subs_path), out_subs,
                           width=timeline.width, height=timeline.height, crf=args.crf, preset=args.preset)
            report["master_subtitled"] = str(out_subs)
            print(f"subtitles: {out_subs}")
    atomic_write_text(args.out / "render_report.json", json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_clips")}, indent=1))
    ok = report["failed"] == 0 and report["pending"] == 0 and rendered_frames == timeline.total_frames
    if "master" in report:
        ok = ok and report["master"].get("ok", False)
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


def cmd_ui(args) -> int:
    from .ui.server import serve_ui
    serve_ui(
        host=args.host,
        port=args.port,
        default_library=args.library,
        initial_project=args.project,
        open_browser=not args.no_browser,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # titles with emoji must not crash a Windows console
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="movie-editor")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="SRT + movies -> numbered clips (full pipeline)")
    _add_out(p); _add_plan_args(p); _add_movies(p); _add_library(p); _add_render_args(p); _add_llm_args(p)
    _add_vlm_args(p, default_vlm="none")
    p.add_argument("--no-render", action="store_true", help="stop after matching (review report.html first)")

    p = sub.add_parser("rerank", help="run AI Director visual rerank on an existing timeline.json")
    _add_out(p); _add_movies(p); _add_library(p); _add_render_args(p)
    p.add_argument("--mode", default=DEFAULT_MODE, choices=MODE_NAMES, help="matching mode profile")
    _add_vlm_args(p, default_vlm="manual")
    p.add_argument("--render", action="store_true", help="re-render swapped clips after reranking")

    p = sub.add_parser("index", help="analyse films into the library")
    _add_movies(p); _add_library(p)
    p.add_argument("--no-faces", action="store_true")

    p = sub.add_parser("faces", help="name the people found in the films")
    _add_movies(p, required=False); _add_library(p)
    p.add_argument("--apply", type=Path, help="persons.txt filled in by you")

    p = sub.add_parser("search", help="find shots by an English description")
    p.add_argument("query")
    _add_movies(p); _add_library(p)
    p.add_argument("--top", type=int, default=15)

    p = sub.add_parser("sources", help="list the sources the script needs; search / download free ones")
    p.add_argument("--srt", required=False, type=Path, default=None, help="script as .srt or plain .txt")
    p.add_argument("--from-plan", type=Path, default=None,
                   help="visual_plan.json or project folder to target missing films, archival events, and weak beats")
    p.add_argument("--movies", nargs=1, required=True, help="movies root folder (one sub-folder per chapter)")
    _add_out(p); _add_library(p); _add_llm_args(p)
    p.add_argument("--fetch", action="store_true", help="download the free sources into the chapter folders")
    p.add_argument("--allow-unverified", action="store_true",
                   help="also download archive.org items without a clear licence (check them yourself)")
    p.add_argument("--photos", type=int, default=6, help="photos per search")
    p.add_argument("--max-gb", type=float, default=20.0, help="download limit per run")
    p.add_argument("--offline", action="store_true", help="only compare the script with your folders, no searching")
    p.add_argument("--youtube-trailers", action="store_true",
                   help="download the trailer of every missing film from YouTube (fair use: your responsibility)")
    p.add_argument("--fill-gaps", action="store_true",
                   help="waterfall fill sparse chapters: PD full films, beat-targeted clips, and vintage interviews")

    p = sub.add_parser("web-login", help="open the chat website once to log in (for --llm web)")
    _add_web_args(p)
    p.add_argument("--test", action="store_true", help="also send a tiny test prompt")

    p = sub.add_parser("plan", help="SRT -> timeline.json only")
    _add_out(p); _add_plan_args(p)

    p = sub.add_parser("render", help="render clips from timeline.json")
    _add_out(p); _add_render_args(p)

    p = sub.add_parser("ui", help="launch the Local Web UI (review, swap clips, run jobs, LAN-ready)")
    p.add_argument("--host", default="127.0.0.1", help="bind address (use 0.0.0.0 to share on LAN)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--project", type=Path, default=None, help="optional project folder to open initially")
    _add_library(p)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")

    args = parser.parse_args(argv)
    handlers = {"run": cmd_run, "rerank": cmd_rerank, "index": cmd_index, "faces": cmd_faces,
                "search": cmd_search, "plan": cmd_plan, "render": cmd_render, "web-login": cmd_web_login,
                "sources": cmd_sources, "ui": cmd_ui}
    try:
        return handlers[args.command](args)
    except MediaToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("cancelled; run the same command again to resume", file=sys.stderr)
        return 130
