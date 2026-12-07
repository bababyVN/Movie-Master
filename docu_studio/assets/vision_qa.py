"""Multimodal Vision QA: builds 3-frame contact sheets for Antigravity Agent or Gemini API verification."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..schema import AssetRef, ProjectPlan, StoryBeat


def _probe_duration_ms(video_path: Path) -> int:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 5000
    cmd = [
        ffprobe, "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return max(1000, int(float(res.stdout.strip()) * 1000))
    except ValueError:
        return 5000


def extract_probe_frames(asset: AssetRef, out_dir: Path, prefix: str, tile_size: tuple[int, int] = (320, 180)) -> list[Image.Image]:
    """Extract 3 representative frames (15%, 50%, 85%) for video or load 1 centered tile for photo."""
    src = Path(asset.path)
    if not src.is_file():
        return []
    if asset.media_type == "photo":
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail(tile_size, Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", tile_size, (18, 18, 22))
            canvas.paste(rgb, ((tile_size[0] - rgb.width) // 2, (tile_size[1] - rgb.height) // 2))
            return [canvas]

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    total_ms = _probe_duration_ms(src)
    start_ms = max(0, asset.source_start_ms)
    end_ms = min(total_ms, asset.source_end_ms) if asset.source_end_ms else total_ms
    if end_ms <= start_ms:
        end_ms = total_ms
    span = max(500, end_ms - start_ms)
    times_ms = [start_ms + int(span * f) for f in (0.15, 0.50, 0.85)]
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Image.Image] = []
    for idx, t_ms in enumerate(times_ms):
        jpg = out_dir / f"{prefix}_{idx}.jpg"
        cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{t_ms / 1000:.3f}", "-i", str(src),
            "-frames:v", "1", "-vf", f"scale={tile_size[0]}:{tile_size[1]}:force_original_aspect_ratio=decrease,pad={tile_size[0]}:{tile_size[1]}:(ow-iw)/2:(oh-ih)/2:black",
            str(jpg),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and jpg.is_file():
            with Image.open(jpg) as im:
                frames.append(im.convert("RGB"))
    return frames


def build_qa_sheet(
    beats: list[StoryBeat],
    out_path: str | Path,
    tmp_dir: Path,
) -> tuple[Path, list[dict]]:
    """Build a multi-beat contact sheet showing 3 frames per video / 1 frame per photo for batch Vision QA."""
    rows_meta: list[dict] = []
    tile_w, tile_h = 300, 168
    label_w = 270
    cols = 3
    row_h = tile_h + 16
    sheet_w = label_w + cols * (tile_w + 8) + 12
    sheet_h = max(1, len(beats)) * row_h + 16
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for r_idx, beat in enumerate(beats):
        y = 8 + r_idx * row_h
        cands = ([beat.chosen_asset] if beat.chosen_asset else []) + list(beat.alternatives)
        chosen = cands[0] if cands else None
        label = (
            f"B{beat.beat_id} [{beat.asset_intent}]\n"
            f"{beat.narration[:55]}\n"
            f"Type: {chosen.media_type if chosen else 'NONE'}"
        )
        draw.multiline_text((10, y + 12), label, fill=(235, 235, 240), font=font, spacing=4)
        frames = extract_probe_frames(chosen, tmp_dir, f"b{beat.beat_id}", (tile_w, tile_h)) if chosen else []
        for c_idx in range(cols):
            x = label_w + c_idx * (tile_w + 8)
            if c_idx < len(frames):
                sheet.paste(frames[c_idx], (x, y))
            elif frames and len(frames) == 1 and c_idx == 0:
                sheet.paste(frames[0], (x, y))
            else:
                draw.rectangle((x, y, x + tile_w, y + tile_h), outline=(60, 60, 70))
        rows_meta.append(
            {
                "beat_id": beat.beat_id,
                "narration": beat.narration,
                "queries": beat.search_queries,
                "asset_path": chosen.path if chosen else "",
                "num_alternatives": len(beat.alternatives),
            }
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "JPEG", quality=88)
    return out, rows_meta


QA_PROMPT = """You are a documentary video director reviewing candidate clips/photos for a narration storyboard.
Each row in the attached contact sheet is labelled B<id> and shows up to 3 frames (start, middle, end) for videos or 1 frame for photos.

For EACH beat listed below, evaluate:
1. Does the visual match the narration / person / scene?
2. Is it free of burned-in subtitles, giant channel watermarks, talking-head YouTubers, or black/blank frames?

Return valid JSON only:
{"verdicts": [{"beat_id": 1, "approved": true, "reason": "short reason"}]}"""


def run_gemini_vision_qa(
    plan: ProjectPlan,
    qa_dir: str | Path,
    *,
    batch_size: int = 8,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> dict:
    """Batch Vision QA using Gemini API (or writes contact sheets for Antigravity Agent manual QA if no API key)."""
    root = Path(qa_dir)
    root.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / ".frames"
    pending = [b for b in plan.beats if b.chosen_asset and b.chosen_asset.qa_status == "pending"]
    summary = {"batches": 0, "approved": 0, "rejected": 0, "sheets": []}

    key = api_key or os.environ.get("GEMINI_API_KEY")
    client = None
    if key:
        from google import genai
        client = genai.Client(api_key=key)

    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        batch_num = start // batch_size + 1
        sheet_path, meta = build_qa_sheet(batch, root / f"qa_sheet_{batch_num:03d}.jpg", tmp_dir)
        summary["sheets"].append(str(sheet_path))
        summary["batches"] += 1
        prompt_path = root / f"qa_prompt_{batch_num:03d}.txt"
        user_prompt = QA_PROMPT + "\n\nBEATS:\n" + json.dumps(meta, indent=2, ensure_ascii=False)
        prompt_path.write_text(user_prompt, encoding="utf-8")

        if client is None:
            continue

        with open(sheet_path, "rb") as fh:
            img_bytes = fh.read()
        from google.genai import types
        resp = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                user_prompt,
            ],
        )
        text = resp.text or ""
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            continue
        verdicts = json.loads(m.group(0)).get("verdicts") or []
        by_id = {int(v["beat_id"]): v for v in verdicts if "beat_id" in v}
        for beat in batch:
            v = by_id.get(beat.beat_id)
            if not v or beat.chosen_asset is None:
                continue
            ok = bool(v.get("approved", True))
            beat.chosen_asset.qa_status = "approved" if ok else "rejected"
            beat.chosen_asset.qa_reason = str(v.get("reason", ""))
            if ok:
                summary["approved"] += 1
            else:
                summary["rejected"] += 1
                if beat.alternatives:
                    beat.chosen_asset = beat.alternatives.pop(0)
                    beat.chosen_asset.qa_status = "pending"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return summary
