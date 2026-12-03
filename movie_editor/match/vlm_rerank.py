"""AI Director Contact-Sheet Visual Reranker.

Builds compact multi-clip candidate grids (contact sheets) and asks a multimodal LLM
(Gemini / OpenRouter / OpenAI / Ollama / manual paste) to pick the option whose visual
action, expression, setting and framing best fit the narration and surrounding sequence.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from ..script.llm_client import LLMUsage
from ..script.visual_plan import Beat
from .assign import Assigner, Window

CLI_VLM_PRESETS: dict[str, list[str]] = {
    "codex": ["codex", "exec", "-i", "{image}", "-"],
    "claude": ["claude", "-p", "--output-format", "text"],
    "gemini-cli": ["gemini", "-p", "{prompt_stdin_hint}"],
}


class CliVisionClient:
    """Invoke a local Agent CLI (Codex CLI, Claude Code, Gemini CLI, or custom command) with disk caching."""

    def __init__(self, cmd_spec: str, cache_dir: Path, timeout_s: int = 300):
        self.cmd_spec = cmd_spec.strip()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.usage = LLMUsage()

    def _build_argv(self, img_path: Path, prompt_path: Path | None) -> list[str]:
        low = self.cmd_spec.lower()
        if low in CLI_VLM_PRESETS:
            raw_tokens = list(CLI_VLM_PRESETS[low])
        else:
            raw_tokens = []
            for tok in shlex.split(self.cmd_spec, posix=False):
                if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                    tok = tok[1:-1]
                raw_tokens.append(tok)
        out: list[str] = []
        for tok in raw_tokens:
            tok = tok.replace("{image}", str(img_path))
            if prompt_path is not None:
                tok = tok.replace("{prompt}", str(prompt_path))
            tok = tok.replace("{prompt_stdin_hint}", "Review the attached image and answer the prompt on stdin.")
            out.append(tok)
        return out

    def complete_vision(self, system: str, user: str, images: list[Path | bytes], temperature: float = 0.1) -> str:
        raw_images = [img.read_bytes() if isinstance(img, Path) else bytes(img) for img in images]
        img_hashes = [hashlib.sha256(b).hexdigest()[:16] for b in raw_images]
        key = hashlib.sha256(
            json.dumps(["cli", self.cmd_spec, system, user, img_hashes]).encode()
        ).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            self.usage.cached += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))["content"]

        tmp_paths: list[Path] = []
        try:
            if images and isinstance(images[0], Path):
                img_path = images[0]
            else:
                fd, tmp_name = tempfile.mkstemp(suffix=".jpg", prefix="ame_vlm_")
                os.close(fd)
                img_path = Path(tmp_name)
                img_path.write_bytes(raw_images[0] if raw_images else b"")
                tmp_paths.append(img_path)

            full_prompt = system + "\n\n" + user + f"\n\n[Image file: {img_path}]\n"
            prompt_path: Path | None = None
            if "{prompt}" in self.cmd_spec:
                fd_p, tmp_p = tempfile.mkstemp(suffix=".txt", prefix="ame_prompt_")
                os.close(fd_p)
                prompt_path = Path(tmp_p)
                prompt_path.write_text(full_prompt, encoding="utf-8")
                tmp_paths.append(prompt_path)

            argv = self._build_argv(img_path, prompt_path)
            proc = subprocess.run(
                argv,
                input=full_prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()[-300:]
                raise RuntimeError(f"CLI VLM failed (exit {proc.returncode}): {err}")
            content = proc.stdout.strip()
        finally:
            for p in tmp_paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

        self.usage.calls += 1
        cache_file.write_text(json.dumps({"content": content}), encoding="utf-8")
        return content

VLM_SYSTEM_PROMPT = """You are a senior film director and video editor reviewing rough-cut footage candidates.
Each image shows a grid of candidate frames for consecutive clips in the video:
- Rows are labelled R1, R2, ... (one row per clip in chronological timeline order).
- Columns 1, 2, ... are candidate shots for that clip. The asterisk (*) marks the currently selected shot.
- Each tile shows a framing tag (CU = close-up, MS = medium shot, WS = wide shot) and the film/timestamp.

For EVERY row listed in the prompt:
1. Choose the single option (1..N) whose visible action, emotion, setting, and framing BEST match the spoken narration (do NOT pick a static face when action/scene fits better).
2. Check cinematic flow across consecutive rows R1 -> Rn: vary framing (CU/MS/WS) and avoid picking near-identical shots back-to-back.
3. Choose 0 ONLY if EVERY single candidate clearly contradicts the narration (wrong person/gender/modern text card/blank).

Answer with valid JSON only, no extra commentary:
{"picks": [{"row": "R1", "choice": 2, "reason": "short <=12 words reason"}]}"""


@dataclass
class RerankConfig:
    scope: str = "smart"  # smart | all | low
    batch_size: int = 5
    num_candidates: int = 6
    tile_width: int = 280
    tile_height: int = 160
    jpeg_quality: int = 84
    smart_score_threshold: float = 0.72
    low_score_threshold: float = 0.45


@dataclass
class RerankCandidate:
    option_num: int
    shot_index: int
    shot_id: int
    window: Window
    base_score: float
    film: str
    shot_size: str
    thumb_path: Path | None
    is_current: bool = False


@dataclass
class RerankRow:
    row_id: str
    clip_pos: int
    clip_id: int
    filename: str
    chapter: str
    duration_s: float
    narration: str
    queries: list[str]
    visual_focus: str
    desired_shot: str
    options: list[RerankCandidate]


@dataclass
class RerankStats:
    selected_clips: int = 0
    batches_total: int = 0
    kept: int = 0
    swapped: int = 0
    rejected: int = 0
    skipped: int = 0
    pending_sheets: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def select_clips_for_rerank(assigner: Assigner, config: RerankConfig) -> list[int]:
    """Select timeline clip positions to review according to ``config.scope``."""
    clips = assigner.tl.clips
    scope = config.scope.lower()
    selected: list[int] = []
    for pos, clip in enumerate(clips):
        if clip.locked or clip.status != "assigned" or pos not in assigner.assignment:
            continue
        if scope == "all":
            selected.append(pos)
            continue
        score = clip.match_score if clip.match_score is not None else 0.0
        if scope == "low":
            if clip.confidence == "low" or score < config.low_score_threshold:
                selected.append(pos)
            continue
        # smart: low confidence, cut-spanning, below high-confidence threshold, or opening clip of a chapter/beat
        prev = clips[pos - 1] if pos > 0 else None
        is_opening = prev is None or clip.chapter != prev.chapter or (
            clip.beat_id is not None and clip.beat_id != prev.beat_id
        )
        if clip.confidence in ("low", "spans_cut") or score < config.smart_score_threshold or is_opening:
            selected.append(pos)
    return selected


def _gather_batch_rows(
    batch_positions: list[int],
    assigner: Assigner,
    thumb_for_shot: Callable[[int, int], Path | None],
    config: RerankConfig,
    reserved: set[int] | None = None,
) -> tuple[list[RerankRow], int]:
    """Gather candidate rows for a batch while reserving offered alternatives to prevent collisions."""
    rows: list[RerankRow] = []
    skipped = 0
    batch_reserved = reserved if reserved is not None else set()
    fps = float(assigner.fps)

    for pos in batch_positions:
        clip = assigner.tl.clips[pos]
        cur_win, cur_base = assigner.assignment[pos]
        cur_shot = assigner.pool.shots[cur_win.shot_index]
        duration_ms = assigner._clip_duration_ms(clip)
        beat: Beat | None = assigner.clip_beat.get(pos)

        cur_mid = cur_win.start_ms + duration_ms // 2
        options: list[RerankCandidate] = [
            RerankCandidate(
                option_num=1,
                shot_index=cur_win.shot_index,
                shot_id=cur_shot.shot_id,
                window=cur_win,
                base_score=float(cur_base),
                film=cur_shot.film_label,
                shot_size=cur_shot.shot_size,
                thumb_path=thumb_for_shot(cur_shot.shot_id, cur_mid),
                is_current=True,
            )
        ]

        seen_scenes = {cur_shot.scene_group}
        seen_indices = {cur_win.shot_index}
        cand_list = assigner.candidates.get(pos, [])
        best_times = assigner.best_time.get(pos)

        for distinct_scene_only, allow_reserved in ((True, False), (False, False), (False, True)):
            if len(options) >= config.num_candidates or (allow_reserved and len(options) >= 2):
                break
            for base, shot_index in cand_list:
                if len(options) >= config.num_candidates or (allow_reserved and len(options) >= 2):
                    break
                if shot_index in seen_indices or shot_index in assigner.used_shots:
                    continue
                if not allow_reserved and shot_index in batch_reserved:
                    continue
                shot = assigner.pool.shots[shot_index]
                if distinct_scene_only and shot.scene_group in seen_scenes:
                    continue
                if assigner._is_duplicate(shot_index):
                    continue
                best_t = int(best_times[shot_index]) if best_times is not None else (shot.start_ms + shot.end_ms) // 2
                win = assigner._window(shot_index, duration_ms, best_t)
                if win is None or not assigner._free(win):
                    continue
                if not allow_reserved and any(c in batch_reserved for c in win.consumed):
                    continue
                seen_indices.add(shot_index)
                seen_scenes.add(shot.scene_group)
                batch_reserved.update(win.consumed)
                mid_ms = win.start_ms + duration_ms // 2
                options.append(
                    RerankCandidate(
                        option_num=len(options) + 1,
                        shot_index=shot_index,
                        shot_id=shot.shot_id,
                        window=win,
                        base_score=float(base),
                        film=shot.film_label,
                        shot_size=shot.shot_size,
                        thumb_path=thumb_for_shot(shot.shot_id, mid_ms),
                        is_current=False,
                    )
                )

        if len(options) < 2:
            skipped += 1
            continue

        row_id = f"R{len(rows) + 1}"
        rows.append(
            RerankRow(
                row_id=row_id,
                clip_pos=pos,
                clip_id=clip.clip_id,
                filename=clip.filename,
                chapter=clip.chapter,
                duration_s=clip.frames / fps,
                narration=clip.narration,
                queries=list(clip.queries[:3]),
                visual_focus=beat.visual_focus if beat else "auto",
                desired_shot=beat.shot if beat else "any",
                options=options,
            )
        )
    return rows, skipped


def _shot_tag(shot_size: str) -> str:
    return {"close-up": "CU", "medium": "MS", "wide": "WS"}.get(shot_size, "")


def _fit_tile(thumb_path: Path | None, w: int, h: int) -> Image.Image:
    canvas = Image.new("RGB", (w, h), (14, 14, 18))
    if thumb_path and thumb_path.is_file():
        try:
            with Image.open(thumb_path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((w, h), Image.Resampling.LANCZOS)
                x = (w - rgb.width) // 2
                y = (h - rgb.height) // 2
                canvas.paste(rgb, (x, y))
                return canvas
        except Exception:
            pass
    draw = ImageDraw.Draw(canvas)
    draw.text((w // 2 - 28, h // 2 - 6), "NO THUMB", fill=(180, 90, 90), font=ImageFont.load_default())
    return canvas


def build_rerank_sheet(rows: list[RerankRow], out_path: Path, config: RerankConfig = RerankConfig()) -> Path:
    """Render a compact JPEG grid of candidate thumbnails for a batch of clips."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gutter_w = 58
    pad_x = 6
    caption_h = 22
    cell_w = config.tile_width + pad_x
    cell_h = config.tile_height + caption_h + 6
    max_cols = max((len(r.options) for r in rows), default=1)
    width = gutter_w + max_cols * cell_w + 6
    height = max(1, len(rows)) * cell_h + 6

    sheet = Image.new("RGB", (width, height), (24, 24, 31))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for r_idx, row in enumerate(rows):
        y0 = 4 + r_idx * cell_h
        draw.text((8, y0 + config.tile_height // 2 - 12), row.row_id, fill=(255, 255, 255), font=font)
        draw.text((8, y0 + config.tile_height // 2 + 4), f"{row.duration_s:.1f}s", fill=(170, 175, 190), font=font)
        for opt in row.options:
            x0 = gutter_w + (opt.option_num - 1) * cell_w
            tile = _fit_tile(opt.thumb_path, config.tile_width, config.tile_height)
            sheet.paste(tile, (x0, y0))
            if opt.is_current:
                draw.rectangle((x0, y0, x0 + config.tile_width - 1, y0 + config.tile_height - 1),
                               outline=(90, 185, 255), width=2)
            label = f"{row.row_id}-{opt.option_num}{'*' if opt.is_current else ''}"
            badge_w = max(40, len(label) * 7 + 8)
            draw.rectangle((x0 + 2, y0 + 2, x0 + badge_w, y0 + 18), fill=(15, 15, 22))
            draw.text((x0 + 6, y0 + 4), label, fill=(130, 220, 255) if opt.is_current else (255, 255, 255), font=font)

            tag = _shot_tag(opt.shot_size)
            if tag:
                tx = x0 + config.tile_width - 26
                draw.rectangle((tx, y0 + 2, x0 + config.tile_width - 2, y0 + 18), fill=(15, 15, 22))
                draw.text((tx + 5, y0 + 4), tag, fill=(255, 215, 110), font=font)

            cap = f"{opt.film[:28]} @{opt.window.start_ms // 1000}s"
            draw.text((x0 + 3, y0 + config.tile_height + 4), cap, fill=(205, 208, 218), font=font)

    tmp = out_path.with_name(out_path.name + ".tmp.jpg")
    sheet.save(tmp, format="JPEG", quality=config.jpeg_quality)
    os.replace(tmp, out_path)
    return out_path


def build_rerank_prompt(rows: list[RerankRow]) -> str:
    lines = ["Review the attached contact sheet and pick the best option for each row:", ""]
    for row in rows:
        q_txt = " | ".join(row.queries[:2]) if row.queries else "(none)"
        opts = ", ".join(
            f"{o.option_num}{'*' if o.is_current else ''}={_shot_tag(o.shot_size) or 'any'}" for o in row.options
        )
        lines.append(
            f"[{row.row_id}] {row.filename} ({row.duration_s:.1f}s, focus={row.visual_focus}, desired_shot={row.desired_shot})\n"
            f"  Narration: {row.narration}\n"
            f"  Visual hints: {q_txt}\n"
            f"  Options: {opts}"
        )
    return "\n".join(lines)


def parse_rerank_answer(text: str) -> dict[str, tuple[int, str]]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found in VLM response")
    data = json.loads(cleaned[start:end + 1])
    picks = data.get("picks")
    if not isinstance(picks, list):
        raise ValueError("VLM response JSON missing 'picks' list")
    out: dict[str, tuple[int, str]] = {}
    for item in picks:
        if not isinstance(item, dict):
            continue
        row = str(item.get("row") or "").strip().upper()
        if not row:
            continue
        try:
            choice = int(item["choice"])
        except (KeyError, TypeError, ValueError):
            continue
        reason = str(item.get("reason") or "").strip()[:160]
        out[row] = (choice, reason)
    return out


def _save_batch_meta(rows: list[RerankRow], path: Path, assigner: Assigner | None = None) -> None:
    payload = [
        {
            "row_id": r.row_id,
            "clip_pos": r.clip_pos,
            "options": [
                {
                    "option_num": o.option_num,
                    "shot_index": o.shot_index,
                    "shot_id": o.shot_id,
                    "source_path": assigner.pool.shots[o.shot_index].source_path if assigner else "",
                    "start_ms": o.window.start_ms,
                    "consumed": list(o.window.consumed),
                    "spans_cut": o.window.spans_cut,
                    "base_score": o.base_score,
                }
                for o in r.options
            ],
        }
        for r in rows
    ]
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def _norm_source_path(p: str) -> str:
    return os.path.normcase(os.path.normpath(p)) if p else ""


def _resolve_meta_option(o: dict, assigner: Assigner, by_path_shot: dict, by_path_start: dict) -> int | None:
    src_path = _norm_source_path(str(o.get("source_path") or ""))
    if src_path:
        sid = o.get("shot_id")
        if sid is not None and (src_path, int(sid)) in by_path_shot:
            return by_path_shot[(src_path, int(sid))]
        start_ms = int(o["start_ms"])
        if (src_path, start_ms) in by_path_start:
            return by_path_start[(src_path, start_ms)]
        # Fallback: find the shot in the same source file containing start_ms (handles re-indexed shot_ids).
        for idx, s in enumerate(assigner.pool.shots):
            if _norm_source_path(s.source_path) == src_path and s.start_ms <= start_ms <= s.end_ms:
                return idx
        return None
    idx = int(o["shot_index"])
    return idx if 0 <= idx < len(assigner.pool.shots) else None


def _load_batch_meta(path: Path, assigner: Assigner) -> list[RerankRow]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    by_path_shot: dict[tuple[str, int], int] = {}
    by_path_start: dict[tuple[str, int], int] = {}
    for idx, s in enumerate(assigner.pool.shots):
        np_path = _norm_source_path(s.source_path)
        by_path_shot[(np_path, s.shot_id)] = idx
        by_path_start[(np_path, s.start_ms)] = idx

    rows: list[RerankRow] = []
    for entry in data:
        pos = int(entry["clip_pos"])
        if pos < 0 or pos >= len(assigner.tl.clips):
            continue
        clip = assigner.tl.clips[pos]
        duration_ms = assigner._clip_duration_ms(clip)
        opts: list[RerankCandidate] = []
        for o in entry["options"]:
            idx = _resolve_meta_option(o, assigner, by_path_shot, by_path_start)
            if idx is None:
                continue
            shot = assigner.pool.shots[idx]
            start_ms = int(o["start_ms"])
            if o.get("source_path"):
                win = assigner._window(idx, duration_ms, start_ms + duration_ms // 2)
                if win is None:
                    win = Window(idx, start_ms, (idx,), bool(o["spans_cut"]))
            else:
                win = Window(idx, start_ms, tuple(int(c) for c in o["consumed"]), bool(o["spans_cut"]))
            opts.append(
                RerankCandidate(
                    option_num=int(o["option_num"]),
                    shot_index=idx,
                    shot_id=shot.shot_id,
                    window=win,
                    base_score=float(o["base_score"]),
                    film=shot.film_label,
                    shot_size=shot.shot_size,
                    thumb_path=None,
                    is_current=(int(o["option_num"]) == 1),
                )
            )
        rows.append(
            RerankRow(
                row_id=str(entry["row_id"]),
                clip_pos=pos,
                clip_id=clip.clip_id,
                filename=clip.filename,
                chapter=clip.chapter,
                duration_s=clip.frames / float(assigner.fps),
                narration=clip.narration,
                queries=list(clip.queries[:3]),
                visual_focus="auto",
                desired_shot="any",
                options=opts,
            )
        )
    return rows


def rerank_timeline(
    assigner: Assigner,
    thumb_for_shot: Callable[[int, int], Path | None],
    mode: str,
    work_dir: Path,
    client=None,
    config: RerankConfig = RerankConfig(),
    progress: Callable[[str], None] = print,
) -> RerankStats:
    """Run Contact-Sheet Visual Rerank over ``assigner`` and update ``assigner.tl`` in place."""
    work_dir.mkdir(parents=True, exist_ok=True)
    positions = select_clips_for_rerank(assigner, config)
    stats = RerankStats(selected_clips=len(positions))
    if not positions:
        return stats

    batches = [positions[i:i + max(1, config.batch_size)] for i in range(0, len(positions), max(1, config.batch_size))]
    stats.batches_total = len(batches)
    swapped_positions: list[int] = []
    global_reserved: set[int] = set()

    for b_idx, batch_positions in enumerate(batches, 1):
        sheet_path = work_dir / f"sheet_{b_idx:03d}.jpg"
        prompt_path = work_dir / f"prompt_{b_idx:03d}.txt"
        answer_path = work_dir / f"answer_{b_idx:03d}.json"
        meta_path = work_dir / f"meta_{b_idx:03d}.json"

        # If manual mode already has a saved meta + non-empty answer, reuse the exact option mapping from disk.
        if mode == "manual" and meta_path.exists() and answer_path.exists() and answer_path.read_text(encoding="utf-8-sig").strip():
            rows = _load_batch_meta(meta_path, assigner)
        else:
            rows, skipped = _gather_batch_rows(batch_positions, assigner, thumb_for_shot, config, global_reserved)
            stats.skipped += skipped
            if not rows:
                continue
            build_rerank_sheet(rows, sheet_path, config)
            prompt_text = build_rerank_prompt(rows)
            if mode == "manual":
                prompt_path.write_text(VLM_SYSTEM_PROMPT + "\n\n" + prompt_text + "\n", encoding="utf-8")
                _save_batch_meta(rows, meta_path, assigner=assigner)
                if not answer_path.exists() or not answer_path.read_text(encoding="utf-8-sig").strip():
                    answer_path.touch()
                    stats.pending_sheets.append(sheet_path)
                    continue

        if mode == "manual":
            raw_answer = answer_path.read_text(encoding="utf-8-sig")
        else:
            if client is None:
                raise ValueError(f"VLM client is required for mode {mode!r}")
            progress(f"vlm: reviewing sheet {b_idx}/{len(batches)} ({len(rows)} clips)")
            raw_answer = client.complete_vision(VLM_SYSTEM_PROMPT, build_rerank_prompt(rows), [sheet_path])

        try:
            picks = parse_rerank_answer(raw_answer)
        except (ValueError, json.JSONDecodeError) as exc:
            stats.warnings.append(f"sheet_{b_idx:03d}: invalid VLM JSON ({exc}); batch skipped")
            stats.skipped += len(rows)
            continue

        for row in rows:
            pick = picks.get(row.row_id)
            if pick is None:
                stats.skipped += 1
                continue
            choice, reason = pick
            clip = assigner.tl.clips[row.clip_pos]
            if choice == 1:
                clip.vlm_status = "kept"
                clip.vlm_reason = reason
                stats.kept += 1
            elif choice == 0:
                clip.vlm_status = "rejected"
                clip.vlm_reason = reason
                clip.confidence = "low"
                stats.rejected += 1
            else:
                chosen = next((o for o in row.options if o.option_num == choice), None)
                if chosen is None:
                    stats.warnings.append(f"{clip.filename}: choice {choice} out of range; kept current")
                    stats.skipped += 1
                    continue
                if row.clip_pos not in assigner.assignment:
                    stats.skipped += 1
                    continue
                orig_win, orig_base = assigner.assignment[row.clip_pos]
                assigner._release(row.clip_pos)
                if assigner._free(chosen.window) and not assigner._is_duplicate(chosen.shot_index):
                    new_base = max(chosen.base_score, 0.55)
                    assigner._take(row.clip_pos, chosen.window, new_base)
                    shot = assigner.pool.shots[chosen.shot_index]
                    clip.source_path = shot.source_path
                    clip.source_start_ms = chosen.window.start_ms
                    clip.shot_id = shot.shot_id
                    clip.scene_group = shot.scene_group
                    clip.film = shot.film_label
                    clip.match_score = round(new_base, 4)
                    clip.confidence = "spans_cut" if chosen.window.spans_cut else "ok"
                    clip.micro_zoom = bool(
                        assigner.cfg.micro_zoom_static and "static" in shot.flags and "photo" not in shot.flags
                    )
                    clip.vlm_status = "swapped"
                    clip.vlm_reason = reason
                    stats.swapped += 1
                    swapped_positions.append(row.clip_pos)
                else:
                    assigner._take(row.clip_pos, orig_win, orig_base)
                    stats.warnings.append(f"{clip.filename}: option {choice} conflicted with another used shot; kept current")
                    stats.skipped += 1

    for pos in swapped_positions:
        assigner.tl.clips[pos].alternatives = assigner._alternatives(pos)

    return stats
