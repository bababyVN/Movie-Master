"""Streaming frame decoder: ffmpeg -> rawvideo pipe, with the real pts of every frame.

Timestamps come from the `showinfo` filter on stderr (one line per output frame, same order as the
pipe), so VFR sources get exact presentation times. `-fps_mode passthrough` keeps every decoded frame
without duplication/dropping. Times are returned in source milliseconds relative to the container
start_time (the same reference `ffmpeg -ss` uses on input).
"""
from __future__ import annotations

import re
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

from ..media import MediaToolError, ffprobe_json, find_tool

_PTS_RE = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*(-?[0-9.eE+-]+)")


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    sar: Fraction
    fps: Fraction | None
    duration_ms: int
    start_time: float

    @property
    def display_width(self) -> float:
        return self.width * float(self.sar)


def probe_video(path: str | Path) -> VideoProbe:
    data = ffprobe_json(path, "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,duration,start_time"
                        ":format=duration,start_time")
    streams = data.get("streams") or []
    if not streams:
        raise MediaToolError(f"no video stream in {path}")
    s = streams[0]
    fmt = data.get("format") or {}
    sar = Fraction(1)
    raw = s.get("sample_aspect_ratio") or "1:1"
    try:
        n, d = (int(x) for x in raw.split(":"))
        if n > 0 and d > 0:
            sar = Fraction(n, d)
    except ValueError:
        pass
    fps = None
    for key in ("avg_frame_rate", "r_frame_rate"):
        v = s.get(key) or ""
        try:
            n, d = (int(x) for x in v.split("/"))
            if n > 0 and d > 0:
                fps = Fraction(n, d)
                break
        except ValueError:
            pass
    dur = fmt.get("duration") or s.get("duration")
    if not dur or dur == "N/A":
        raise MediaToolError(f"unknown duration for {path}")
    start = fmt.get("start_time") or s.get("start_time") or "0"
    try:
        start_f = float(start)
    except ValueError:
        start_f = 0.0
    return VideoProbe(int(s.get("width") or 0), int(s.get("height") or 0), sar, fps,
                      int(round(float(dur) * 1000)), start_f)


def output_size(probe: VideoProbe, width: int) -> tuple[int, int]:
    """Output frame size with square pixels (SAR applied), even dimensions."""
    dw = probe.display_width or probe.width
    h = int(round(width * probe.height / dw / 2)) * 2
    return width, max(2, h)


class FrameReader:
    """Iterate (t_ms, frame_bgr) over all frames of the first video stream.

    hwaccel: 'cuda', 'auto' or 'none'. If a hardware decode fails before any frame is produced
    the reader transparently restarts on CPU.
    """

    def __init__(self, path: str | Path, width: int = 384, hwaccel: str = "auto", probe: VideoProbe | None = None):
        self.path = Path(path)
        self.probe = probe or probe_video(path)
        self.width, self.height = output_size(self.probe, width)
        self.hwaccel = hwaccel
        self.used_hwaccel: str | None = None
        self.frames = 0

    def _cmd(self, hwaccel: str) -> list[str]:
        cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
        if hwaccel == "cuda":
            cmd += ["-hwaccel", "cuda"]
        elif hwaccel == "auto":
            cmd += ["-hwaccel", "auto"]
        cmd += ["-i", str(self.path), "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", f"scale={self.width}:{self.height}:flags=area,setsar=1,showinfo=checksum=0",
                "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        return cmd

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        attempts = [self.hwaccel] if self.hwaccel == "none" else [self.hwaccel, "none"]
        last_err = ""
        produced_total = 0
        for hw in attempts:
            produced = 0
            gen = self._run(hw)
            try:
                for item in gen:
                    produced += 1
                    if produced <= produced_total:
                        continue
                    produced_total = produced
                    yield item
                self.used_hwaccel = hw
                return
            except _DecodeFailed as e:
                last_err = str(e)
        raise MediaToolError(f"decode failed for {self.path}: {last_err}")

    def _run(self, hwaccel: str) -> Iterator[tuple[int, np.ndarray]]:
        proc = subprocess.Popen(self._cmd(hwaccel), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                bufsize=1 << 22)
        pts: list[float] = []
        tail: list[str] = []
        cond = threading.Condition()
        done = [False]

        def read_stderr():
            for raw in proc.stderr:
                line = raw.decode("utf-8", "replace")
                m = _PTS_RE.search(line)
                if m:
                    with cond:
                        pts.append(float(m.group(3)))
                        cond.notify_all()
                else:
                    tail.append(line)
                    del tail[:-30]
            with cond:
                done[0] = True
                cond.notify_all()

        t = threading.Thread(target=read_stderr, daemon=True)
        t.start()
        frame_bytes = self.width * self.height * 3
        start = self.probe.start_time
        n = 0
        try:
            while True:
                buf = _read_exact(proc.stdout, frame_bytes)
                if buf is None:
                    break
                with cond:
                    while len(pts) <= n and not done[0]:
                        cond.wait(20)
                    if len(pts) <= n:
                        raise _DecodeFailed("missing showinfo timestamp")
                    ts = pts[n]
                frame = np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3)
                n += 1
                self.frames = n
                yield int(round((ts - start) * 1000)), frame
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.wait()
            t.join(5)
        if proc.returncode != 0 or n == 0:
            raise _DecodeFailed(f"ffmpeg exit {proc.returncode}: {''.join(tail)[-800:]}")


class _DecodeFailed(Exception):
    pass


def _read_exact(stream, n: int) -> bytes | None:
    buf = stream.read(n)
    if not buf:
        return None
    while len(buf) < n:
        more = stream.read(n - len(buf))
        if not more:
            return None
        buf += more
    return buf
