"""Command line entry point.

  movie-editor plan   --srt script.srt --out OUT [--sources FILE_OR_DIR ...]
  movie-editor render --out OUT
  movie-editor run    --srt script.srt --sources FILE_OR_DIR ... --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from .allocation import spread_allocate
from .media import MediaToolError, collect_sources, probe_audio_seconds, probe_source
from .render import RenderSettings, concat_master, render_timeline
from .segmentation import SegmentationConfig
from .srt import load_srt
from .timebase import fps_to_str, ms_to_frame, parse_fps, seconds_to_frame
from .timeline import Timeline, atomic_write_text, build_timeline


def _parse_resolution(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", required=True, type=Path, help="output project folder")


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--srt", required=True, type=Path)
    p.add_argument("--voice", type=Path, help="optional voice file; defines exact total length")
    p.add_argument("--tail-ms", type=int, default=0, help="extra footage after the last subtitle (no voice)")
    p.add_argument("--fps", default="24")
    p.add_argument("--resolution", default="1920x1080")
    p.add_argument("--min-sec", type=float, default=3.0)
    p.add_argument("--max-sec", type=float, default=5.0)
    p.add_argument("--sources", nargs="*", default=[], help="movie files or folders")


def _add_render_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 8) // 4))
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--no-master", action="store_true")


def cmd_plan(args: argparse.Namespace) -> Timeline:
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

    mid = int(round((args.min_sec + args.max_sec) / 2 * 1000))
    config = SegmentationConfig(min_ms=int(args.min_sec * 1000), max_ms=int(args.max_sec * 1000),
                                pref_low_ms=mid - 500, pref_high_ms=mid + 500)
    t0 = time.perf_counter()
    timeline = build_timeline(doc, fps, total_frames, width, height, config, str(args.srt))
    lengths = [c.frames for c in timeline.clips]
    print(f"plan: {len(lengths)} clips, {total_frames} frames @ {fps_to_str(fps)}, "
          f"min {min(lengths) / fps:.3f}s max {max(lengths) / fps:.3f}s avg {sum(lengths) / len(lengths) / fps:.3f}s "
          f"({time.perf_counter() - t0:.1f}s)")
    for w in timeline.warnings:
        print(f"warning: {w}")

    if args.sources:
        infos = []
        for path in collect_sources(args.sources):
            try:
                infos.append(probe_source(path))
            except MediaToolError as exc:
                print(f"skip source: {exc}")
        for w in spread_allocate(timeline, infos):
            timeline.warnings.append(w)
        assigned = sum(1 for c in timeline.clips if c.status == "assigned")
        print(f"allocate: {assigned} assigned, {len(timeline.clips) - assigned} placeholders from {len(infos)} sources")
    else:
        spread_allocate(timeline, [])

    args.out.mkdir(parents=True, exist_ok=True)
    timeline.save(args.out)
    atomic_write_text(args.out / "srt_report.json", json.dumps(
        [{"kind": i.kind, "cue": i.cue_index, "message": i.message} for i in doc.issues], indent=1))
    print(f"saved {args.out / 'timeline.json'}")
    return timeline


def cmd_render(args: argparse.Namespace, timeline: Timeline | None = None) -> int:
    timeline = timeline or Timeline.load(args.out)
    settings = RenderSettings(timeline.fps, timeline.width, timeline.height, args.crf, args.preset)
    report = render_timeline(timeline, args.out, settings, workers=args.workers)
    timeline.save(args.out)
    rendered_frames = sum(c.frames for c in timeline.clips if c.render_status in ("ok", "padded"))
    report["frames_expected"] = timeline.total_frames
    report["frames_rendered_verified"] = rendered_frames
    if not args.no_master and report["failed"] == 0 and report["pending"] == 0:
        print("master: concatenating clips")
        report["master"] = concat_master(timeline, args.out, settings)
    atomic_write_text(args.out / "render_report.json", json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_clips")}, indent=1))
    ok = report["failed"] == 0 and report["pending"] == 0 and rendered_frames == timeline.total_frames
    if "master" in report:
        ok = ok and report["master"].get("ok", False)
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movie-editor")
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan", help="SRT -> timeline.json (no render)")
    _add_common(p_plan)
    _add_plan_args(p_plan)
    p_render = sub.add_parser("render", help="render clips from timeline.json")
    _add_common(p_render)
    _add_render_args(p_render)
    p_run = sub.add_parser("run", help="plan + render")
    _add_common(p_run)
    _add_plan_args(p_run)
    _add_render_args(p_run)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            cmd_plan(args)
            return 0
        if args.command == "render":
            return cmd_render(args)
        return cmd_render(args, cmd_plan(args))
    except MediaToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("cancelled; run the same command again to resume", file=sys.stderr)
        return 130
