"""Command-line interface for Docu-Studio."""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from .assets.hunter import hunt_for_plan
from .assets.overlays import ensure_default_pack
from .assets.pool import (
    VideoPoolCatalog,
    build_pool_catalog_sheets,
    discover_and_fetch_pool,
    index_video_pool,
    match_beats_to_pool,
    tag_pool_with_gemini,
)
from .assets.vision_qa import run_gemini_vision_qa
from .capcut.exporter import default_capcut_drafts_dir, export_to_capcut
from .planner import enrich_heuristic, enrich_with_gemini
from .schema import AssetRef, ProjectPlan, StoryBeat
from .srt_aligner import cues_to_beats, parse_srt
from .tts import probe_audio_duration_ms, split_script_lines, synthesize_synced_windows


def _cmd_init(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    proj.mkdir(parents=True, exist_ok=True)
    pack = ensure_default_pack(proj / "pack", watermark_label=args.watermark_label)
    plan = ProjectPlan(
        project_name=args.name or proj.name,
        video_title=args.title or (args.name or proj.name),
        fps=args.fps,
        watermark_path=str(pack["watermark"].resolve()),
        grain_overlay_path=str(pack["grain"].resolve()),
        vignette_path=str(pack["vignette"].resolve()),
        sfx_transition_path=str(pack["sfx"].resolve()),
    )
    out_json = proj / "storyboard.json"
    plan.save(out_json)
    print(f"Initialized project at {proj}")
    print(f"Storyboard: {out_json}")
    return 0


def _cmd_tts(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    proj.mkdir(parents=True, exist_ok=True)
    text = Path(args.script).read_text(encoding="utf-8-sig")
    lines = split_script_lines(text)
    wav_path, srt_path, total_ms = synthesize_synced_windows(
        lines,
        proj / "voice.wav",
        proj / "script.srt",
        rate=args.rate,
        sentence_gap_ms=args.sentence_gap_ms,
        section_gap_ms=args.section_gap_ms,
    )
    print(f"Synthesized {len(lines)} synced cues ({total_ms / 1000:.2f}s) -> {wav_path} & {srt_path}")
    return 0


def _cmd_align_srt(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    plan_path = proj / "storyboard.json"
    cues = parse_srt(args.srt)
    total_ms = args.total_ms
    if total_ms is None and args.voice:
        probed = probe_audio_duration_ms(args.voice)
        if probed > 0:
            total_ms = probed
    beats = cues_to_beats(
        cues,
        total_duration_ms=total_ms,
        target_ms=args.target_ms,
        min_ms=args.min_ms,
        max_ms=args.max_ms,
    )
    if plan_path.is_file():
        plan = ProjectPlan.load(plan_path)
    else:
        pack = ensure_default_pack(proj / "pack", watermark_label=args.watermark_label)
        plan = ProjectPlan(
            project_name=args.name or proj.name,
            video_title=args.title or (args.name or proj.name),
            watermark_path=str(pack["watermark"].resolve()),
            grain_overlay_path=str(pack["grain"].resolve()),
            vignette_path=str(pack["vignette"].resolve()),
            sfx_transition_path=str(pack["sfx"].resolve()),
        )
    plan.srt_path = str(Path(args.srt).resolve())
    if args.voice:
        plan.voice_path = str(Path(args.voice).resolve())
    if args.bgm:
        plan.bgm_path = str(Path(args.bgm).resolve())
    plan.beats = beats
    plan.save(plan_path)
    print(f"Aligned {len(cues)} cues -> {len(beats)} story beats in {plan_path}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    plan_path = proj / "storyboard.json"
    plan = ProjectPlan.load(plan_path)
    if args.mode == "gemini":
        count = enrich_with_gemini(plan, topic=args.topic, batch_size=args.batch_size, model=args.model)
    else:
        count = enrich_heuristic(plan, topic=args.topic)
    plan.save(plan_path)
    print(f"Enriched {count}/{len(plan.beats)} beats ({args.mode}) -> {plan_path}")
    return 0


def _cmd_pool_build(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    pool_dir = proj / "pool"
    plan_path = proj / "storyboard.json"
    plan = ProjectPlan.load(plan_path)
    queries = list(args.queries or [])
    if not queries:
        seen_q: set[str] = set()
        for b in plan.beats:
            if b.asset_intent in ("movie_clip", "bts_clip", "auto"):
                for q in b.search_queries[:1]:
                    if q not in seen_q:
                        seen_q.add(q)
                        queries.append(q)
    sources = []
    if args.local_movies:
        for ext in ("*.mp4", "*.mkv", "*.mov", "*.webm"):
            for f in sorted(Path(args.local_movies).rglob(ext)):
                srt = f.with_suffix(".srt")
                sources.append(
                    {
                        "id": f.stem,
                        "title": f.stem,
                        "url": f"local://{f.name}",
                        "path": str(f.resolve()),
                        "srt_path": str(srt.resolve()) if srt.is_file() else "",
                        "query": plan.video_title,
                    }
                )
    if not args.no_youtube and len(sources) < args.max_sources:
        sources.extend(
            discover_and_fetch_pool(
                queries[:max(4, args.max_sources * 2)],
                pool_dir,
                max_sources=max(0, args.max_sources - len(sources)),
                progress=lambda m: print(m, flush=True),
            )
        )
    catalog = index_video_pool(
        sources,
        pool_dir,
        topic=plan.video_title,
        max_shots_per_source=args.max_shots_per_source,
    )
    sheets = build_pool_catalog_sheets(catalog, pool_dir / "sheets")
    tagged = tag_pool_with_gemini(catalog, pool_dir / "sheets") if args.gemini_tag else 0
    cat_path = catalog.save(pool_dir / "catalog.json")
    print(f"Built pool: {len(sources)} videos -> {len(catalog.shots)} clean shots ({len(sheets)} sheets, {tagged} Gemini-tagged) -> {cat_path}")
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    plan_path = proj / "storyboard.json"
    plan = ProjectPlan.load(plan_path)
    catalog = VideoPoolCatalog.load(proj / "pool" / "catalog.json")
    stats = match_beats_to_pool(plan, catalog, max_photo_share=args.max_photo_share)
    plan.save(plan_path)
    print(f"Pool match summary: {stats} -> {plan_path}")
    return 0


def _cmd_hunt(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    plan_path = proj / "storyboard.json"
    plan = ProjectPlan.load(plan_path)
    found = hunt_for_plan(
        plan,
        proj / "media",
        local_footage_dir=args.local_movies,
        enable_youtube=not args.no_youtube,
        enable_photos=not args.no_photos,
        limit_beats=args.limit,
        progress=lambda m: print(m, flush=True),
    )
    plan.save(plan_path)
    print(f"Hunted candidates for {found}/{len(plan.beats)} beats -> {plan_path}")
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    plan_path = proj / "storyboard.json"
    plan = ProjectPlan.load(plan_path)
    summary = run_gemini_vision_qa(plan, proj / "qa", batch_size=args.batch_size, model=args.model)
    plan.save(plan_path)
    print(f"Vision QA summary: {summary}")
    return 0


def _cmd_export_capcut(args: argparse.Namespace) -> int:
    proj = Path(args.project_dir)
    plan = ProjectPlan.load(proj / "storyboard.json")
    drafts_root = Path(args.capcut_dir) if args.capcut_dir else default_capcut_drafts_dir()
    res = export_to_capcut(
        plan,
        drafts_root=drafts_root,
        draft_name=args.draft_name or plan.project_name,
        allow_replace=True,
        register_in_root=args.register_in_capcut,
    )
    print(f"Exported CapCut draft: {res.draft_dir}")
    print(f"Timeline ID: {res.timeline_id} | Duration: {res.total_duration_ms / 1000:.2f}s | Placeholders: {res.placeholders_used}")
    print(f"Tracks: {', '.join(res.tracks_created)}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Create a synthetic 15-second multi-layer demo project and export to CapCut format for verification."""
    from PIL import Image, ImageDraw

    demo_dir = Path(args.project_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)
    pack = ensure_default_pack(demo_dir / "pack", watermark_label="DOCU")

    # Create sample 4:3 still photo & 16:9 clip + sample voice WAV via FFmpeg
    media_dir = demo_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    photo_4_3 = media_dir / "archival_4x3.jpg"
    im = Image.new("RGB", (960, 720), (48, 52, 60))
    d = ImageDraw.Draw(im)
    d.rectangle((80, 80, 880, 640), outline=(210, 210, 210), width=6)
    d.text((250, 340), "ARCHIVAL 4:3 PHOTO (KEN BURNS + BLUR PILLARS)", fill=(240, 240, 240))
    im.save(photo_4_3, "JPEG")

    clip_16_9 = media_dir / "sample_16x9.mp4"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and not clip_16_9.is_file():
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip_16_9),
            ],
            check=True,
        )

    voice_wav = media_dir / "demo_voice.wav"
    if ffmpeg and not voice_wav.is_file():
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "sine=frequency=220:duration=15",
                "-ac", "1", "-ar", "44100", str(voice_wav),
            ],
            check=True,
        )

    plan = ProjectPlan(
        project_name="DocuStudio_Demo",
        video_title="Cinema Secrets Behind the Demo",
        fps=30,
        voice_path=str(voice_wav.resolve()),
        bgm_path=str(voice_wav.resolve()),
        bgm_volume=0.08,
        sfx_transition_path=str(pack["sfx"].resolve()),
        watermark_path=str(pack["watermark"].resolve()),
        grain_overlay_path=str(pack["grain"].resolve()),
        vignette_path=str(pack["vignette"].resolve()),
        beats=[
            StoryBeat(
                beat_id=1,
                start_ms=0,
                end_ms=4500,
                narration="Hook: Before television history changed forever...",
                is_hook=True,
                chosen_asset=AssetRef(path=str(clip_16_9.resolve()), media_type="video", source_start_ms=0, source_end_ms=4500, qa_status="approved"),
            ),
            StoryBeat(
                beat_id=2,
                start_ms=4500,
                end_ms=7500,
                narration="Title transition into the documentary.",
                is_hook=True,
                is_title_card=True,
                chosen_asset=AssetRef(path=str(photo_4_3.resolve()), media_type="photo", qa_status="approved"),
            ),
            StoryBeat(
                beat_id=3,
                start_ms=7500,
                end_ms=11500,
                narration="Number one, the conversation that changed television.",
                section_number=1,
                section_title="The Conversation That Changed Television",
                is_section_start=True,
                chosen_asset=AssetRef(path=str(photo_4_3.resolve()), media_type="photo", qa_status="approved"),
            ),
            StoryBeat(
                beat_id=4,
                start_ms=11500,
                end_ms=15000,
                narration="Gene Roddenberry had a bold vision.",
                section_number=1,
                section_title="The Conversation That Changed Television",
                lower_third_label="Gene Roddenberry",
                chosen_asset=AssetRef(path=str(clip_16_9.resolve()), media_type="video", source_start_ms=1000, source_end_ms=4500, qa_status="approved"),
            ),
        ],
    )
    plan.save(demo_dir / "storyboard.json")
    out_root = Path(args.capcut_dir) if args.capcut_dir else (demo_dir / "capcut_out")
    res = export_to_capcut(
        plan,
        drafts_root=out_root,
        draft_name=plan.project_name,
        allow_replace=True,
        register_in_root=args.register_in_capcut,
    )
    print(f"Demo CapCut draft ready: {res.draft_dir}")
    print(f"Tracks: {', '.join(res.tracks_created)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docu-studio", description="Agentic documentary studio with CapCut export")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a new documentary project folder")
    p_init.add_argument("project_dir")
    p_init.add_argument("--name", default="")
    p_init.add_argument("--title", default="")
    p_init.add_argument("--fps", type=int, default=30)
    p_init.add_argument("--watermark-label", default="DOCU")
    p_init.set_defaults(func=_cmd_init)

    p_tts = sub.add_parser("tts", help="Generate sample-exact voice.wav + 0ms-drift script.srt from script.txt")
    p_tts.add_argument("project_dir")
    p_tts.add_argument("--script", required=True)
    p_tts.add_argument("--rate", type=int, default=0)
    p_tts.add_argument("--sentence-gap-ms", type=int, default=380)
    p_tts.add_argument("--section-gap-ms", type=int, default=750)
    p_tts.set_defaults(func=_cmd_tts)

    p_align = sub.add_parser("align-srt", help="Convert SRT into story beats in storyboard.json")
    p_align.add_argument("project_dir")
    p_align.add_argument("--srt", required=True)
    p_align.add_argument("--voice", default="")
    p_align.add_argument("--bgm", default="")
    p_align.add_argument("--name", default="")
    p_align.add_argument("--title", default="")
    p_align.add_argument("--watermark-label", default="DOCU")
    p_align.add_argument("--target-ms", type=int, default=4500)
    p_align.add_argument("--min-ms", type=int, default=3000)
    p_align.add_argument("--max-ms", type=int, default=7000)
    p_align.add_argument("--total-ms", type=int, default=None)
    p_align.set_defaults(func=_cmd_align_srt)

    p_plan = sub.add_parser("plan", help="Enrich storyboard.json beats with asset_intent, queries, and lower-thirds")
    p_plan.add_argument("project_dir")
    p_plan.add_argument("--mode", choices=["heuristic", "gemini"], default="heuristic")
    p_plan.add_argument("--topic", default="")
    p_plan.add_argument("--batch-size", type=int, default=25)
    p_plan.add_argument("--model", default="gemini-2.5-flash")
    p_plan.set_defaults(func=_cmd_plan)

    p_pool = sub.add_parser("pool-build", help="Download core source videos, detect scene cuts, and build catalog sheets")
    p_pool.add_argument("project_dir")
    p_pool.add_argument("--queries", nargs="*", default=None)
    p_pool.add_argument("--local-movies", default=None)
    p_pool.add_argument("--max-sources", type=int, default=5)
    p_pool.add_argument("--max-shots-per-source", type=int, default=28)
    p_pool.add_argument("--no-youtube", action="store_true")
    p_pool.add_argument("--gemini-tag", action="store_true")
    p_pool.set_defaults(func=_cmd_pool_build)

    p_match = sub.add_parser("match", help="Match storyboard beats against pool/catalog.json (~80% movie B-roll)")
    p_match.add_argument("project_dir")
    p_match.add_argument("--max-photo-share", type=float, default=0.25)
    p_match.set_defaults(func=_cmd_match)

    p_hunt = sub.add_parser("hunt", help="Search & download targeted B-roll sections and archival photos")
    p_hunt.add_argument("project_dir")
    p_hunt.add_argument("--local-movies", default=None)
    p_hunt.add_argument("--no-youtube", action="store_true")
    p_hunt.add_argument("--no-photos", action="store_true")
    p_hunt.add_argument("--limit", type=int, default=None)
    p_hunt.set_defaults(func=_cmd_hunt)

    p_qa = sub.add_parser("qa", help="Build 3-frame contact sheets and run Vision QA")
    p_qa.add_argument("project_dir")
    p_qa.add_argument("--batch-size", type=int, default=8)
    p_qa.add_argument("--model", default="gemini-2.5-flash")
    p_qa.set_defaults(func=_cmd_qa)

    p_exp = sub.add_parser("export-capcut", help="Export storyboard.json into a multi-layer CapCut draft")
    p_exp.add_argument("project_dir")
    p_exp.add_argument("--capcut-dir", default=None)
    p_exp.add_argument("--draft-name", default=None)
    p_exp.add_argument("--register-in-capcut", action="store_true")
    p_exp.set_defaults(func=_cmd_export_capcut)

    p_demo = sub.add_parser("demo", help="Generate a 15-second demo CapCut project")
    p_demo.add_argument("project_dir")
    p_demo.add_argument("--capcut-dir", default=None)
    p_demo.add_argument("--register-in-capcut", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
