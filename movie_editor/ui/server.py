"""Lightweight Local Web UI server (stdlib ThreadingHTTPServer, LAN-ready)."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..library import Library
from ..match.vlm_rerank import CLI_VLM_PRESETS
from ..modes import MODES
from ..stages import apply_person_names
from ..timebase import format_timestamp, frame_to_ms
from ..timeline import Timeline

REPO_DIR = Path(__file__).resolve().parents[2]
INDEX_HTML = Path(__file__).resolve().with_name("index.html")


def _is_allowed_path(target: Path, allowed_roots: set[Path]) -> bool:
    try:
        resolved = target.resolve()
    except OSError:
        return False
    for root in allowed_roots:
        try:
            r = root.resolve()
        except OSError:
            continue
        if resolved == r or resolved.is_relative_to(r):
            return True
    return False


def _lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


class JobManager:
    """Thread-safe single-worker subprocess runner with live log streaming."""

    def __init__(self, repo_dir: Path = REPO_DIR):
        self.repo_dir = repo_dir
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._job_id = 0
        self._action = ""
        self._command: list[str] = []
        self._status = "idle"  # idle | running | done | needs_user | failed | cancelled
        self._exit_code: int | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._logs: list[str] = []

    def start(self, action: str, cli_args: list[str]) -> dict:
        with self._lock:
            if self._status == "running" and self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("A job is already running; wait for it to finish or cancel it first.")
            self._job_id += 1
            job_id = self._job_id
            cmd = [sys.executable, "-m", "movie_editor", *cli_args]
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            self._action = action
            self._command = cmd
            self._status = "running"
            self._exit_code = None
            self._started_at = time.time()
            self._finished_at = None
            self._logs = [f"$ {' '.join(cli_args)}"]
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            proc = self._proc

        threading.Thread(target=self._pump, args=(job_id, proc), daemon=True).start()
        return {"ok": True, "job_id": job_id, "command": " ".join(cli_args)}

    def _pump(self, job_id: int, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                with self._lock:
                    if job_id == self._job_id:
                        self._logs.append(line.rstrip("\r\n"))
            rc = proc.wait()
        except Exception as exc:
            with self._lock:
                if job_id == self._job_id:
                    self._logs.append(f"[ui error] {exc}")
                    self._status = "failed"
                    self._exit_code = -1
                    self._finished_at = time.time()
            return

        with self._lock:
            if job_id != self._job_id:
                return
            self._exit_code = rc
            self._finished_at = time.time()
            if self._status == "cancelled":
                return
            if rc == 0:
                self._status = "done"
            elif rc == 3:
                self._status = "needs_user"
            else:
                self._status = "failed"

    def cancel(self) -> bool:
        with self._lock:
            proc = self._proc
            if self._status != "running" or proc is None or proc.poll() is not None:
                return False
            self._status = "cancelled"
            self._logs.append("[ui] Cancelling job...")
            proc.terminate()
            return True

    def status(self, since: int = 0) -> dict:
        with self._lock:
            since = max(0, min(since, len(self._logs)))
            return {
                "job_id": self._job_id,
                "action": self._action,
                "status": self._status,
                "exit_code": self._exit_code,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "logs": self._logs[since:],
                "next_offset": len(self._logs),
            }


@dataclass
class UIState:
    default_library: Path
    initial_project: Path | None = None
    allowed_roots: set[Path] = field(default_factory=set)
    jobs: JobManager = field(default_factory=JobManager)

    def __post_init__(self) -> None:
        self.default_library = Path(self.default_library).resolve()
        self.allowed_roots.add(self.default_library)
        self.allowed_roots.add(self.default_library.parent)
        self.allowed_roots.add(REPO_DIR)
        if self.initial_project is not None:
            self.initial_project = Path(self.initial_project).resolve()
            self.allowed_roots.add(self.initial_project)

    def register_project(self, out_dir: Path) -> Path:
        p = Path(out_dir).resolve()
        self.allowed_roots.add(p)
        return p


def _discover_projects(state: UIState) -> list[dict]:
    found: dict[Path, float] = {}
    if state.initial_project and (state.initial_project / "timeline.json").is_file():
        p = state.initial_project.resolve()
        found[p] = (p / "timeline.json").stat().st_mtime
    base = state.default_library.parent
    if base.is_dir():
        for child in base.iterdir():
            if not child.is_dir() or child.name.startswith(".") or child.name.lower() in ("films", "models"):
                continue
            tl = child / "timeline.json"
            if tl.is_file():
                found[child.resolve()] = tl.stat().st_mtime
            else:
                try:
                    for sub in child.iterdir():
                        if sub.is_dir() and sub.name.lower() not in ("films", "clips", "thumbs"):
                            tl2 = sub / "timeline.json"
                            if tl2.is_file():
                                found[sub.resolve()] = tl2.stat().st_mtime
                except OSError:
                    continue
    ranked = sorted(found.items(), key=lambda kv: -kv[1])[:40]
    return [{"path": str(p), "name": p.name, "mtime": mt} for p, mt in ranked]


def _thumb_url(lib_path: Path, shot_id: int | None, ms: int | None) -> str | None:
    if shot_id is None:
        return None
    q = urllib.parse.urlencode({"library": str(lib_path), "shot_id": shot_id, "ms": ms or 0})
    return f"/api/thumb?{q}"


def _file_url(path: Path) -> str:
    return "/api/file?" + urllib.parse.urlencode({"path": str(path)})


def _project_payload(out_dir: Path, lib_path: Path) -> dict:
    tl = Timeline.load(out_dir)
    fps = tl.fps
    clips_dir = out_dir / "clips"
    vlm_dir = out_dir / "vlm"
    sheets = sorted(vlm_dir.glob("sheet_*.jpg")) if vlm_dir.is_dir() else []
    empty_answers = [
        p for p in (sorted(vlm_dir.glob("answer_*.json")) if vlm_dir.is_dir() else [])
        if not p.read_text(encoding="utf-8-sig").strip()
    ]
    render_report = {}
    rr_path = out_dir / "render_report.json"
    if rr_path.is_file():
        try:
            render_report = json.loads(rr_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    clips_out = []
    for c in tl.clips:
        dur_ms = int(round(c.frames * 1000 / float(fps)))
        mid_ms = (c.source_start_ms or 0) + dur_ms // 2
        clip_mp4 = clips_dir / c.filename
        alts = []
        for idx, alt in enumerate(c.alternatives):
            a_mid = (alt.get("source_start_ms") or 0) + dur_ms // 2
            alts.append({
                "index": idx,
                "shot_id": alt.get("shot_id"),
                "film": alt.get("film"),
                "source_start_ms": alt.get("source_start_ms"),
                "score": alt.get("score"),
                "thumb_url": _thumb_url(lib_path, alt.get("shot_id"), a_mid),
            })
        clips_out.append({
            "clip_id": c.clip_id,
            "filename": c.filename,
            "chapter": c.chapter,
            "timeline_start": format_timestamp(frame_to_ms(c.start_frame, fps)),
            "duration_s": round(c.frames / float(fps), 2),
            "narration": c.narration,
            "film": c.film,
            "shot_id": c.shot_id,
            "source_start_ms": c.source_start_ms,
            "source_time": format_timestamp(c.source_start_ms) if c.source_start_ms is not None else "",
            "match_score": c.match_score,
            "confidence": c.confidence,
            "status": c.status,
            "render_status": c.render_status,
            "locked": c.locked,
            "micro_zoom": c.micro_zoom,
            "vlm_status": c.vlm_status,
            "vlm_reason": c.vlm_reason,
            "queries": c.queries,
            "thumb_url": _thumb_url(lib_path, c.shot_id, mid_ms),
            "video_url": _file_url(clip_mp4) if clip_mp4.is_file() else None,
            "alternatives": alts,
        })

    master_mp4 = out_dir / "master_video.mp4"
    voice_mp4 = out_dir / "master_with_voice.mp4"
    return {
        "out": str(out_dir),
        "library": str(lib_path),
        "srt_path": tl.srt_path,
        "total_duration": format_timestamp(frame_to_ms(tl.total_frames, fps)),
        "fps": str(fps),
        "clips_count": len(tl.clips),
        "master_url": _file_url(master_mp4) if master_mp4.is_file() else None,
        "master_with_voice_url": _file_url(voice_mp4) if voice_mp4.is_file() else None,
        "report_url": _file_url(out_dir / "report.html") if (out_dir / "report.html").is_file() else None,
        "vlm_sheets": [{"name": s.name, "url": _file_url(s)} for s in sheets],
        "vlm_pending_count": len(empty_answers),
        "render_report": render_report,
        "clips": clips_out,
    }


def _parse_faces_file(persons_path: Path, review_dir: Path) -> list[dict]:
    sections: list[dict] = []
    cur: dict | None = None
    for raw in persons_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        hdr = re.match(r"^\[(.*?)\]\s+source=(\d+)(?:\s+sheet=(.+))?$", line)
        if hdr:
            sheet_name = (hdr.group(3) or "").strip()
            sheet_path = review_dir / sheet_name if sheet_name else None
            cur = {
                "film": hdr.group(1),
                "source_id": int(hdr.group(2)),
                "sheet_name": sheet_name,
                "sheet_url": _file_url(sheet_path) if sheet_path and sheet_path.is_file() else None,
                "clusters": [],
            }
            sections.append(cur)
            continue
        m = re.match(r"^cluster\s+(\d+)\s+\((\d+)\)\s*=\s*(.*?)(?:\s+#\s*(.*))?$", line)
        if m and cur is not None:
            cur["clusters"].append({
                "cluster": int(m.group(1)),
                "count": int(m.group(2)),
                "name": m.group(3).strip(),
                "hint": (m.group(4) or "").strip(),
            })
    return sections


def _update_faces_file(persons_path: Path, assignments: dict[str, str]) -> None:
    lines_out: list[str] = []
    current_sid: str | None = None
    for raw in persons_path.read_text(encoding="utf-8").splitlines():
        hdr = re.match(r"^\s*\[.*\]\s+source=(\d+)", raw)
        if hdr:
            current_sid = hdr.group(1)
            lines_out.append(raw)
            continue
        m = re.match(r"^(\s*cluster\s+(\d+)\s*(?:\(\d+\))?\s*=)\s*(.*?)(\s+#.*)?$", raw)
        if m and current_sid is not None:
            key = f"{current_sid}:{m.group(2)}"
            if key in assignments:
                val = assignments[key].strip()
                comment = m.group(4) or ""
                lines_out.append(f"{m.group(1)} {val}{comment}")
                continue
        lines_out.append(raw)
    persons_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")


def _build_job_args(payload: dict, default_lib: Path) -> tuple[str, list[str]]:
    action = str(payload.get("action") or "run").lower()
    out_dir = str(payload.get("out") or "").strip()
    lib_dir = str(payload.get("library") or default_lib).strip()
    movies = [m.strip() for m in str(payload.get("movies") or "").splitlines() if m.strip()]
    if not movies and isinstance(payload.get("movies_list"), list):
        movies = [str(m).strip() for m in payload["movies_list"] if str(m).strip()]

    if action == "render":
        if not out_dir:
            raise ValueError("Output folder (--out) is required")
        args = ["render", "--out", out_dir]
        if payload.get("mux_voice"):
            args += ["--mux-voice", str(payload["mux_voice"]).strip()]
        return action, args

    if action == "faces":
        if not movies:
            raise ValueError("Movies folder is required to scan faces")
        return action, ["faces", "--movies", *movies, "--library", lib_dir]

    if action == "sources":
        if not movies or not out_dir:
            raise ValueError("Both Movies root folder and Output folder are required")
        srt = str(payload.get("srt") or "").strip()
        from_plan = str(payload.get("from_plan") or "").strip()
        if not srt and not from_plan:
            raise ValueError("Either SRT file or --from-plan (visual_plan.json / project folder) is required")
        args = ["sources", "--movies", movies[0], "--out", out_dir, "--library", lib_dir]
        if srt:
            args += ["--srt", srt]
        if from_plan:
            args += ["--from-plan", from_plan]
        else:
            args += ["--llm", str(payload.get("llm") or "manual")]
            if payload.get("llm_model"):
                args += ["--llm-model", str(payload["llm_model"]).strip()]
        if payload.get("fetch"):
            args.append("--fetch")
        if payload.get("youtube_trailers"):
            args.append("--youtube-trailers")
        if payload.get("fill_gaps"):
            args.append("--fill-gaps")
        if payload.get("allow_unverified"):
            args.append("--allow-unverified")
        if payload.get("offline"):
            args.append("--offline")
        if payload.get("replan"):
            args.append("--replan")
        return action, args

    if action == "rerank":
        if not out_dir or not movies:
            raise ValueError("Both output folder (--out) and movies folder (--movies) are required")
        args = [
            "rerank",
            "--out", out_dir,
            "--movies", *movies,
            "--library", lib_dir,
            "--mode", str(payload.get("mode") or "top15"),
            "--vlm", str(payload.get("vlm") or "manual"),
            "--vlm-scope", str(payload.get("vlm_scope") or "smart"),
        ]
        if payload.get("vlm_model"):
            args += ["--vlm-model", str(payload["vlm_model"]).strip()]
        if payload.get("vlm_cmd"):
            args += ["--vlm-cmd", str(payload["vlm_cmd"]).strip()]
        if payload.get("vlm_base_url"):
            args += ["--vlm-base-url", str(payload["vlm_base_url"]).strip()]
        if payload.get("render_after"):
            args.append("--render")
        if payload.get("mux_voice"):
            args += ["--mux-voice", str(payload["mux_voice"]).strip()]
        return action, args

    # default: run
    srt = str(payload.get("srt") or "").strip()
    if not srt or not movies or not out_dir:
        raise ValueError("SRT file, Movies folder, and Output folder are required")
    args = [
        "run",
        "--srt", srt,
        "--movies", *movies,
        "--out", out_dir,
        "--library", lib_dir,
        "--mode", str(payload.get("mode") or "top15"),
        "--llm", str(payload.get("llm") or "manual"),
        "--vlm", str(payload.get("vlm") or "none"),
        "--vlm-scope", str(payload.get("vlm_scope") or "smart"),
    ]
    if payload.get("voice"):
        args += ["--voice", str(payload["voice"]).strip()]
        if payload.get("auto_mux_voice"):
            args += ["--mux-voice", str(payload["voice"]).strip()]
    if payload.get("llm_model"):
        args += ["--llm-model", str(payload["llm_model"]).strip()]
    if payload.get("vlm_model"):
        args += ["--vlm-model", str(payload["vlm_model"]).strip()]
    if payload.get("vlm_cmd"):
        args += ["--vlm-cmd", str(payload["vlm_cmd"]).strip()]
    if payload.get("vlm_base_url"):
        args += ["--vlm-base-url", str(payload["vlm_base_url"]).strip()]
    if payload.get("no_render"):
        args.append("--no-render")
    if payload.get("replan"):
        args.append("--replan")
    return "run", args


def create_server(host: str, port: int, state: UIState) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return  # keep terminal clean for job logs

        def _send_json(self, status: int, data: dict) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _serve_file(self, path: Path) -> None:
            if not _is_allowed_path(path, state.allowed_roots):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "access denied for path outside allowed roots"})
                return
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"file not found: {path.name}"})
                return
            ctype, _ = mimetypes.guess_type(str(path))
            ctype = ctype or "application/octet-stream"
            size = path.stat().st_size
            rng = self.headers.get("Range")
            try:
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",", 1)[0].strip()
                    start_s, end_s = spec.split("-", 1)
                    if start_s == "":
                        length = int(end_s)
                        start = max(0, size - length)
                        end = size - 1
                    else:
                        start = int(start_s)
                        end = int(end_s) if end_s else size - 1
                    end = min(end, size - 1)
                    if start > end or start < 0:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk_len = end - start + 1
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(chunk_len))
                    self.end_headers()
                    with path.open("rb") as fh:
                        fh.seek(start)
                        left = chunk_len
                        while left > 0:
                            buf = fh.read(min(65536, left))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            left -= len(buf)
                else:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with path.open("rb") as fh:
                        while True:
                            buf = fh.read(65536)
                            if not buf:
                                break
                            self.wfile.write(buf)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            route = parsed.path

            if route == "/":
                raw = INDEX_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if route == "/api/config":
                self._send_json(HTTPStatus.OK, {
                    "default_library": str(state.default_library),
                    "initial_project": str(state.initial_project) if state.initial_project else "",
                    "repo_dir": str(REPO_DIR),
                    "modes": [{"name": m.name, "description": m.description} for m in MODES.values()],
                    "vlm_providers": ["none", "manual", "gemini", "ollama", "cli", "openrouter", "openai"],
                    "cli_presets": list(CLI_VLM_PRESETS.keys()),
                })
                return

            if route == "/api/projects":
                self._send_json(HTTPStatus.OK, {"projects": _discover_projects(state)})
                return

            if route == "/api/project":
                out_str = (qs.get("out") or [""])[0].strip()
                lib_str = (qs.get("library") or [str(state.default_library)])[0].strip()
                if not out_str:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing 'out' parameter"})
                    return
                out_dir = Path(out_str)
                if not (out_dir / "timeline.json").is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"timeline.json not found in {out_dir}"})
                    return
                out_resolved = state.register_project(out_dir)
                lib_resolved = Path(lib_str).resolve()
                state.allowed_roots.add(lib_resolved)
                try:
                    self._send_json(HTTPStatus.OK, _project_payload(out_resolved, lib_resolved))
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if route == "/api/thumb":
                lib_dir = Path((qs.get("library") or [str(state.default_library)])[0]).resolve()
                db_path = lib_dir / "library.sqlite"
                if not db_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "library.sqlite not found"})
                    return
                try:
                    shot_id = int((qs.get("shot_id") or ["0"])[0])
                    target_ms = int((qs.get("ms") or ["0"])[0])
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid shot_id or ms"})
                    return
                con = sqlite3.connect(str(db_path), timeout=10)
                try:
                    rows = con.execute("SELECT t_ms, thumb_path FROM keyframes WHERE shot_id=?", (shot_id,)).fetchall()
                finally:
                    con.close()
                if not rows:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "no keyframes for shot"})
                    return
                rel = min(rows, key=lambda r: abs(int(r[0]) - target_ms))[1]
                img_path = (lib_dir / rel).resolve()
                if not _is_allowed_path(img_path, {lib_dir}) or not img_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "thumb file missing"})
                    return
                raw = img_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(raw)
                return

            if route == "/api/file":
                raw_path = (qs.get("path") or [""])[0].strip()
                if not raw_path:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing 'path'"})
                    return
                self._serve_file(Path(raw_path))
                return

            if route == "/api/faces":
                lib_dir = Path((qs.get("library") or [str(state.default_library)])[0]).resolve()
                state.allowed_roots.add(lib_dir)
                review_dir = lib_dir / "faces_review"
                persons_path = review_dir / "persons.txt"
                if not persons_path.is_file():
                    self._send_json(HTTPStatus.OK, {"exists": False, "path": str(persons_path), "sections": []})
                    return
                self._send_json(HTTPStatus.OK, {
                    "exists": True,
                    "path": str(persons_path),
                    "sections": _parse_faces_file(persons_path, review_dir),
                })
                return

            if route == "/api/job/status":
                since = int((qs.get("since") or ["0"])[0])
                self._send_json(HTTPStatus.OK, state.jobs.status(since))
                return

            if route == "/api/sources":
                out_str = (qs.get("out") or [""])[0].strip()
                if not out_str:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing 'out' parameter"})
                    return
                out_dir = state.register_project(Path(out_str))
                plan_path = out_dir / "sources_plan.json"
                found_path = out_dir / "sources_found.json"
                md_path = out_dir / "sources_needed.md"
                plan = json.loads(plan_path.read_text(encoding="utf-8-sig")) if plan_path.is_file() else []
                found = json.loads(found_path.read_text(encoding="utf-8-sig")) if found_path.is_file() else {}
                md_text = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
                self._send_json(HTTPStatus.OK, {
                    "out": str(out_dir),
                    "has_plan": plan_path.is_file(),
                    "has_found": found_path.is_file(),
                    "plan": plan,
                    "found": found,
                    "report_md": md_text,
                })
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            route = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"})
                return

            if route == "/api/clip/swap":
                out_dir = state.register_project(Path(str(body.get("out") or "")))
                clip_id = int(body.get("clip_id") or 0)
                alt_index = int(body.get("alt_index") if body.get("alt_index") is not None else -1)
                tl = Timeline.load(out_dir)
                clip = next((c for c in tl.clips if c.clip_id == clip_id), None)
                if clip is None or alt_index < 0 or alt_index >= len(clip.alternatives):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid clip_id or alt_index"})
                    return
                alt = clip.alternatives[alt_index]
                new_shot_id = alt.get("shot_id")
                conflict = next(
                    (c for c in tl.clips if c.clip_id != clip.clip_id and c.status == "assigned" and c.shot_id == new_shot_id),
                    None,
                )
                if conflict is not None:
                    self._send_json(HTTPStatus.CONFLICT, {
                        "error": f"Shot #{new_shot_id} is already used by {conflict.filename} (no-repeat policy)."
                    })
                    return
                old_alt = {
                    "shot_id": clip.shot_id,
                    "source_path": clip.source_path,
                    "film": clip.film,
                    "source_start_ms": clip.source_start_ms,
                    "score": clip.match_score,
                }
                remaining = [a for i, a in enumerate(clip.alternatives) if i != alt_index]
                if old_alt["shot_id"] is not None:
                    remaining.insert(0, old_alt)
                clip.alternatives = remaining[:5]
                clip.shot_id = new_shot_id
                clip.source_path = alt.get("source_path")
                clip.source_start_ms = alt.get("source_start_ms")
                clip.film = alt.get("film")
                clip.match_score = alt.get("score")
                clip.confidence = "ok"
                clip.render_status = "pending"
                clip.vlm_status = "swapped"
                clip.vlm_reason = "Picked in Web UI"
                tl.save(out_dir)
                self._send_json(HTTPStatus.OK, {"ok": True, "clip_id": clip.clip_id, "shot_id": clip.shot_id})
                return

            if route == "/api/clip/lock":
                out_dir = state.register_project(Path(str(body.get("out") or "")))
                clip_id = int(body.get("clip_id") or 0)
                locked = bool(body.get("locked"))
                tl = Timeline.load(out_dir)
                clip = next((c for c in tl.clips if c.clip_id == clip_id), None)
                if clip is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "clip not found"})
                    return
                clip.locked = locked
                tl.save(out_dir)
                self._send_json(HTTPStatus.OK, {"ok": True, "clip_id": clip.clip_id, "locked": clip.locked})
                return

            if route == "/api/faces/save":
                lib_dir = Path(str(body.get("library") or state.default_library)).resolve()
                persons_path = lib_dir / "faces_review" / "persons.txt"
                if not persons_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "persons.txt not found"})
                    return
                if "assignments" in body and isinstance(body["assignments"], dict):
                    _update_faces_file(persons_path, {str(k): str(v) for k, v in body["assignments"].items()})
                elif "text" in body:
                    persons_path.write_text(str(body["text"]), encoding="utf-8")
                with Library.open(lib_dir) as lib:
                    saved = apply_person_names(lib, persons_path)
                self._send_json(HTTPStatus.OK, {"ok": True, "saved": saved})
                return

            if route == "/api/job/start":
                try:
                    if body.get("out"):
                        state.register_project(Path(str(body["out"])))
                    if body.get("library"):
                        state.allowed_roots.add(Path(str(body["library"])).resolve())
                    action, cli_args = _build_job_args(body, state.default_library)
                    info = state.jobs.start(action, cli_args)
                    self._send_json(HTTPStatus.OK, info)
                except (ValueError, RuntimeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if route == "/api/job/cancel":
                self._send_json(HTTPStatus.OK, {"cancelled": state.jobs.cancel()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return ThreadingHTTPServer((host, port), Handler)


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    default_library: Path = Path(".."),
    initial_project: Path | None = None,
    open_browser: bool = True,
) -> None:
    state = UIState(default_library=default_library, initial_project=initial_project)
    server = create_server(host, port, state)
    actual_port = server.server_address[1]
    local_url = f"http://127.0.0.1:{actual_port}"
    print(f"UI running at {local_url}")
    if host == "0.0.0.0":
        ip = _lan_ip()
        if ip:
            print(f"LAN access:   http://{ip}:{actual_port}")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nUI stopped.")
    finally:
        server.shutdown()
        server.server_close()
