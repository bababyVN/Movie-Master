"""Targeted media hunter with global anti-repeat, multi-source photos, and YouTube section cutting."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..schema import AssetRef, ProjectPlan, StoryBeat
from ..srt_aligner import parse_srt
from .media_prep import compute_phash, crop_black_bars_if_needed, hamming_distance, probe_video_info

USER_AGENT = "DocuStudio/0.2 (documentary research tool)"
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
_SPAM_TITLE_RE = re.compile(
    r"\b(reaction|podcast|livestream|stream vod|ai generated|ai cover|fan made|fanmade|gameplay|roblox|minecraft)\b",
    re.IGNORECASE,
)
_SKIP_PHOTO_RE = re.compile(
    r"\b(grave|tomb|headstone|plaque|wax|statue|autograph|signature|mural|walk of fame|svg|logo|icon|flag)\b",
    re.IGNORECASE,
)
_WATERMARK_DOMAINS = ("gettyimages", "shutterstock", "alamy", "istockphoto", "dreamstime", "123rf", "depositphotos")


def _safe_name(text: str, limit: int = 80) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", text)
    return re.sub(r"\s+", "_", cleaned).strip(" ._")[:limit] or "asset"


def _norm_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def _http_json(url: str, params: dict | None = None, timeout: float = 20.0) -> dict:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params, doseq=True)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: float = 45.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    part.replace(dest)
    return dest


@dataclass
class HunterState:
    """Tracks already-used URLs, perceptual hashes, and YouTube timestamp intervals across all beats."""

    used_urls: set[str] = field(default_factory=set)
    used_phashes: list[int] = field(default_factory=list)
    used_yt_windows: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    used_local_windows: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    phash_threshold: int = 8

    def is_photo_duplicate(self, path: Path) -> bool:
        ph = compute_phash(path)
        if ph is None:
            return False
        return any(hamming_distance(ph, prev) <= self.phash_threshold for prev in self.used_phashes)

    def register_photo(self, path: Path, url: str = "") -> None:
        if url:
            self.used_urls.add(url)
        ph = compute_phash(path)
        if ph is not None:
            self.used_phashes.append(ph)

    def yt_window_free(self, video_url: str, start_s: int, end_s: int, gap_s: int = 6) -> bool:
        for a, b in self.used_yt_windows.get(video_url, []):
            if not (end_s + gap_s <= a or start_s >= b + gap_s):
                return False
        return True

    def register_yt_window(self, video_url: str, start_s: int, end_s: int) -> None:
        self.used_yt_windows.setdefault(video_url, []).append((start_s, end_s))

    def local_window_free(self, path: str, start_ms: int, end_ms: int, gap_ms: int = 3000) -> bool:
        for a, b in self.used_local_windows.get(path, []):
            if not (end_ms + gap_ms <= a or start_ms >= b + gap_ms):
                return False
        return True

    def register_local_window(self, path: str, start_ms: int, end_ms: int) -> None:
        self.used_local_windows.setdefault(path, []).append((start_ms, end_ms))


# ------------------------------------------------------------------ Local Film + SRT Hunter
def search_local_srt(
    local_dir: str | Path,
    query: str,
    state: HunterState | None = None,
    min_clip_ms: int = 4500,
    max_hits: int = 3,
) -> list[AssetRef]:
    """Search local .srt files paired with video files while enforcing non-overlapping intervals."""
    root = Path(local_dir)
    if not root.is_dir():
        return []
    q_words = _norm_words(query)
    if not q_words:
        return []

    hits: list[tuple[int, AssetRef]] = []
    for srt_file in sorted(root.rglob("*.srt")):
        video_file = next(
            (srt_file.with_suffix(ext) for ext in VIDEO_EXT if srt_file.with_suffix(ext).is_file()),
            None,
        )
        if video_file is None:
            continue
        resolved = str(video_file.resolve())
        try:
            cues = parse_srt(srt_file)
        except Exception:
            continue
        for cue in cues:
            overlap = len(q_words & _norm_words(cue.text))
            if overlap == 0:
                continue
            start_ms = max(0, cue.start_ms - 1000)
            end_ms = max(start_ms + min_clip_ms, cue.end_ms + 1500)
            if state and not state.local_window_free(resolved, start_ms, end_ms):
                continue
            hits.append(
                (
                    overlap,
                    AssetRef(
                        path=resolved,
                        media_type="video",
                        source_start_ms=start_ms,
                        source_end_ms=end_ms,
                        source_url=f"local://{video_file.name}",
                        licence="local-source",
                        qa_status="pending",
                        qa_reason=f"Matched local SRT ({overlap} kw): {cue.text[:60]}",
                    ),
                )
            )
    hits.sort(key=lambda item: -item[0])
    chosen = [ref for _, ref in hits[:max_hits]]
    if state and chosen:
        state.register_local_window(chosen[0].path, chosen[0].source_start_ms, chosen[0].source_end_ms or chosen[0].source_start_ms + min_clip_ms)
    return chosen


# ------------------------------------------------------------------ Multi-Source Photo Hunters
def search_wikimedia_photos(query: str, limit: int = 4, min_side: int = 640) -> list[dict]:
    """Search Wikimedia Commons for high-res archival photos."""
    data = _http_json(
        "https://commons.wikimedia.org/w/api.php",
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": 20,
            "prop": "imageinfo",
            "iiprop": "url|size|extmetadata|mime",
            "iiurlwidth": 1920,
        },
    )
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    results: list[dict] = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        w, h = int(info.get("width") or 0), int(info.get("height") or 0)
        if min(w, h) < min_side:
            continue
        meta = info.get("extmetadata") or {}
        licence = (meta.get("LicenseShortName") or {}).get("value", "")
        low_lic = licence.lower()
        if any(bad in low_lic for bad in ("non-commercial", "-nc", "-nd", "fair use")):
            continue
        title = page.get("title", "").removeprefix("File:")
        if _SKIP_PHOTO_RE.search(title):
            continue
        url = info.get("thumburl") if w > 1920 else info.get("url")
        if not url:
            continue
        results.append(
            {
                "title": title,
                "url": url,
                "page_url": info.get("descriptionurl", url),
                "licence": licence or "Wikimedia Commons",
            }
        )
        if len(results) >= limit:
            break
    return results


def search_wikipedia_photos(query: str, limit: int = 4, min_side: int = 600) -> list[dict]:
    """Search English Wikipedia article images (captures TV/film/personality stills beyond raw Commons)."""
    search = _http_json(
        "https://en.wikipedia.org/w/api.php",
        {"action": "query", "list": "search", "srsearch": query, "srlimit": 3, "format": "json"},
    )
    titles = [item["title"] for item in (search.get("query") or {}).get("search", []) if item.get("title")]
    if not titles:
        return []
    img_query = _http_json(
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "titles": "|".join(titles[:2]),
            "prop": "images",
            "imlimit": 20,
            "format": "json",
        },
    )
    file_titles: list[str] = []
    for page in (img_query.get("query") or {}).get("pages", {}).values():
        for im in page.get("images") or []:
            t = im.get("title", "")
            low = t.lower()
            if low.endswith((".jpg", ".jpeg", ".png")) and not _SKIP_PHOTO_RE.search(low):
                file_titles.append(t)
    if not file_titles:
        return []
    info_data = _http_json(
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "titles": "|".join(file_titles[:15]),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1920,
            "format": "json",
        },
    )
    out: list[dict] = []
    for page in (info_data.get("query") or {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        w, h = int(info.get("width") or 0), int(info.get("height") or 0)
        if min(w, h) < min_side:
            continue
        url = info.get("thumburl") if w > 1920 else info.get("url")
        if not url:
            continue
        meta = info.get("extmetadata") or {}
        licence = (meta.get("LicenseShortName") or {}).get("value", "") or "Wikipedia media (verify Fair Use/CC)"
        out.append(
            {
                "title": page.get("title", "").removeprefix("File:"),
                "url": url,
                "page_url": info.get("descriptionurl", url),
                "licence": licence,
            }
        )
        if len(out) >= limit:
            break
    return out


def search_openverse_photos(query: str, limit: int = 4, min_side: int = 640) -> list[dict]:
    """Search Openverse API for Creative Commons / Public Domain photography."""
    data = _http_json(
        "https://api.openverse.org/v1/images/",
        {"q": query, "page_size": 12, "license_type": "commercial,modification"},
    )
    out: list[dict] = []
    for item in data.get("results") or []:
        url = str(item.get("url") or "")
        if not url or any(bad in url.lower() for bad in _WATERMARK_DOMAINS):
            continue
        w, h = int(item.get("width") or 0), int(item.get("height") or 0)
        if w and h and min(w, h) < min_side:
            continue
        title = str(item.get("title") or query)
        if _SKIP_PHOTO_RE.search(title):
            continue
        out.append(
            {
                "title": title[:90],
                "url": url,
                "page_url": str(item.get("foreign_landing_url") or url),
                "licence": f"Openverse ({item.get('license', 'CC')})",
            }
        )
        if len(out) >= limit:
            break
    return out


def search_loc_photos(query: str, limit: int = 4) -> list[dict]:
    """Search Library of Congress Prints & Photographs API."""
    data = _http_json("https://www.loc.gov/pictures/search/", {"q": query, "fo": "json", "c": max(6, limit * 2)})
    out: list[dict] = []
    for item in data.get("results") or []:
        title = str(item.get("title") or "").strip()
        if not title or _SKIP_PHOTO_RE.search(title):
            continue
        img = item.get("image") or {}
        url = str(img.get("full") or img.get("thumb") or "")
        if url.startswith("//"):
            url = "https:" + url
        if not url:
            continue
        page_url = str((item.get("links") or {}).get("item") or url)
        if page_url.startswith("//"):
            page_url = "https:" + page_url
        out.append(
            {
                "title": title[:100],
                "url": url,
                "page_url": page_url,
                "licence": "Library of Congress (public domain)",
            }
        )
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------ YouTube Targeted Clip Hunter
def search_youtube_candidates(query: str, max_results: int = 5, min_s: int = 20, max_s: int = 2400) -> list[dict]:
    """Search YouTube via yt-dlp flat extraction without downloading videos."""
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True, "socket_timeout": 15}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{max_results}:{query}", download=False)
    out: list[dict] = []
    for entry in info.get("entries") or []:
        title = str(entry.get("title") or "")
        dur = float(entry.get("duration") or 0)
        if dur and not (min_s <= dur <= max_s):
            continue
        if _SPAM_TITLE_RE.search(title):
            continue
        vid = entry.get("id")
        url = entry.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
        if not url:
            continue
        out.append(
            {
                "id": vid or "",
                "title": title,
                "url": url,
                "duration": dur,
                "channel": str(entry.get("channel") or entry.get("uploader") or ""),
            }
        )
    return out


def find_youtube_timestamp(
    video_url: str,
    keywords: str,
    work_dir: Path,
    *,
    duration_s: float = 0.0,
    window_s: int = 12,
    state: HunterState | None = None,
) -> tuple[int, int]:
    """Locate the best unused (start_s, end_s) window from YouTube captions or varied offsets."""
    import yt_dlp

    sub_dir = work_dir / ".subs_tmp"
    sub_dir.mkdir(parents=True, exist_ok=True)
    stem = sub_dir / _safe_name(video_url.split("v=")[-1], 32)
    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": ["en"],
        "subtitlesformat": "srt/vtt/best",
        "outtmpl": str(stem) + ".%(ext)s",
        "socket_timeout": 15,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])
    except Exception:
        pass

    srt_file = next(iter(sorted(sub_dir.glob(f"{stem.name}*.srt"))), None)
    candidates: list[tuple[int, int, int]] = []
    if srt_file is not None:
        kw = _norm_words(keywords)
        for cue in parse_srt(srt_file):
            score = len(kw & _norm_words(cue.text))
            s = max(0, cue.start_ms // 1000 - 2)
            candidates.append((score, s, s + window_s))
        candidates.sort(key=lambda item: -item[0])
    shutil.rmtree(sub_dir, ignore_errors=True)

    for _, s, e in candidates:
        if state is None or state.yt_window_free(video_url, s, e):
            return s, e

    # Fallback: pick non-overlapping offset across the video's duration
    max_start = max(15, int(duration_s - window_s - 5)) if duration_s > window_s + 15 else 60
    for frac in (0.12, 0.35, 0.58, 0.78, 0.22, 0.48, 0.68):
        s = max(5, int(max_start * frac))
        e = s + window_s
        if state is None or state.yt_window_free(video_url, s, e):
            return s, e
    return 10, 10 + window_s


def download_youtube_section(video_url: str, start_s: int, end_s: int, dest_mp4: Path, crop_bars: bool = True) -> Path:
    """Download only [start_s, end_s] (video-only <=1080p) using yt-dlp + ffmpeg and strip black bars."""
    import yt_dlp

    dest_mp4.parent.mkdir(parents=True, exist_ok=True)
    if dest_mp4.is_file():
        return dest_mp4
    stem = dest_mp4.with_suffix("")
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "outtmpl": str(stem) + ".%(ext)s",
        "format": "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]/b[height<=1080]",
        "download_ranges": yt_dlp.utils.download_range_func(None, [(float(start_s), float(end_s))]),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
        "overwrites": True,
        "retries": 1,
        "socket_timeout": 20,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_url, download=True)
        saved = Path(ydl.prepare_filename(info))
    if not saved.exists():
        candidate = next(iter(sorted(dest_mp4.parent.glob(f"{dest_mp4.stem}.*"))), None)
        if candidate is None:
            raise RuntimeError(f"yt-dlp produced no file for {video_url}")
        saved = candidate
    if saved != dest_mp4:
        if saved.suffix.lower() != ".mp4":
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg:
                subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(saved), "-an", "-c:v", "copy", str(dest_mp4)],
                    check=True,
                )
                saved.unlink(missing_ok=True)
            else:
                saved.replace(dest_mp4)
        else:
            saved.replace(dest_mp4)
    if crop_bars:
        clean_path, was_cropped = crop_black_bars_if_needed(dest_mp4)
        if was_cropped and clean_path != dest_mp4:
            clean_path.replace(dest_mp4)
    _, _, dur_ms = probe_video_info(dest_mp4)
    if not dest_mp4.is_file() or dest_mp4.stat().st_size < 30_000 or dur_ms < 1000:
        dest_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded clip invalid/empty for {video_url}")
    return dest_mp4


# ------------------------------------------------------------------ Orchestrator
def _gather_photos_for_queries(
    queries: list[str],
    beat_dir: Path,
    state: HunterState,
    limit: int,
    progress: Callable[[str], None],
    beat_id: int,
) -> list[AssetRef]:
    found: list[AssetRef] = []
    searchers = (
        ("wikimedia", search_wikimedia_photos),
        ("wikipedia", search_wikipedia_photos),
        ("openverse", search_openverse_photos),
        ("loc", search_loc_photos),
    )
    for q in queries[:2]:
        for src_name, fn in searchers:
            if len(found) >= limit:
                return found
            try:
                items = fn(q, limit=3)
            except Exception as exc:
                progress(f"beat {beat_id}: {src_name} search skipped ({exc})")
                items = []
            for idx, ph in enumerate(items):
                if len(found) >= limit:
                    break
                if ph["page_url"] in state.used_urls or ph["url"] in state.used_urls:
                    continue
                ext = Path(urllib.parse.urlparse(ph["url"]).path).suffix.lower()
                if ext not in IMAGE_EXT:
                    ext = ".jpg"
                dest = beat_dir / f"photo_{src_name}_{len(found) + 1}_{_safe_name(ph['title'], 32)}{ext}"
                try:
                    if not dest.is_file():
                        _download_file(ph["url"], dest)
                    if state.is_photo_duplicate(dest):
                        dest.unlink(missing_ok=True)
                        continue
                    state.register_photo(dest, ph["page_url"])
                    state.used_urls.add(ph["url"])
                    found.append(
                        AssetRef(
                            path=str(dest.resolve()),
                            media_type="photo",
                            source_url=ph["page_url"],
                            licence=ph["licence"],
                            qa_status="pending",
                            qa_reason=f"{src_name}: {q}",
                        )
                    )
                except Exception as exc:
                    dest.unlink(missing_ok=True)
                    progress(f"beat {beat_id}: photo download skipped ({exc})")
    return found


def hunt_beat_assets(
    beat: StoryBeat,
    media_dir: Path,
    *,
    state: HunterState | None = None,
    local_footage_dir: Path | None = None,
    enable_youtube: bool = True,
    enable_photos: bool = True,
    max_alternatives: int = 3,
    progress: Callable[[str], None] = print,
) -> list[AssetRef]:
    """Find targeted non-duplicate candidate assets for a single StoryBeat."""
    state = state or HunterState()
    beat_dir = media_dir / f"beat_{beat.beat_id:04d}"
    beat_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[AssetRef] = []
    queries = beat.search_queries or [beat.narration[:80]]

    # 1. Local film + SRT matches
    if local_footage_dir is not None:
        for q in queries[:2]:
            candidates.extend(
                search_local_srt(local_footage_dir, q, state=state, min_clip_ms=max(4000, beat.duration_ms))
            )

    # 2. Multi-source archival photos (Wikimedia + Wikipedia + Openverse + LoC)
    if enable_photos and beat.asset_intent in ("archival_photo", "auto"):
        photo_target = max_alternatives if beat.asset_intent == "archival_photo" else max(1, max_alternatives - 1)
        candidates.extend(_gather_photos_for_queries(queries, beat_dir, state, photo_target, progress, beat.beat_id))

    # 3. Targeted YouTube clip sections (with +5s buffer to avoid slow-motion stretching)
    if enable_youtube and beat.asset_intent in ("movie_clip", "bts_clip", "auto") and len(candidates) < max_alternatives:
        q = queries[0]
        try:
            yt_hits = search_youtube_candidates(q, max_results=4)
        except Exception as exc:
            progress(f"beat {beat.beat_id}: youtube search failed ({exc})")
            yt_hits = []
        win_s = max(9, (beat.duration_ms // 1000) + 5)
        for idx, hit in enumerate(yt_hits[:2]):
            if len(candidates) >= max_alternatives:
                break
            dest = beat_dir / f"yt_{idx + 1}_{_safe_name(hit['title'], 36)}.mp4"
            try:
                start_s, end_s = find_youtube_timestamp(
                    hit["url"],
                    f"{q} {beat.narration[:60]}",
                    beat_dir,
                    duration_s=float(hit.get("duration") or 0),
                    window_s=win_s,
                    state=state,
                )
                download_youtube_section(hit["url"], start_s, end_s, dest, crop_bars=True)
                state.register_yt_window(hit["url"], start_s, end_s)
                candidates.append(
                    AssetRef(
                        path=str(dest.resolve()),
                        media_type="video",
                        source_start_ms=0,
                        source_end_ms=(end_s - start_s) * 1000,
                        source_url=hit["url"],
                        licence="YouTube (Fair Use commentary - user verified)",
                        qa_status="pending",
                        qa_reason=f"YT {start_s}-{end_s}s: {hit['title'][:45]}",
                    )
                )
            except Exception as exc:
                progress(f"beat {beat.beat_id}: yt section download skipped ({exc})")

    # 4. Fallback to archival photo if YouTube yielded nothing for a video beat
    if enable_photos and not candidates:
        candidates.extend(_gather_photos_for_queries(queries, beat_dir, state, 2, progress, beat.beat_id))

    if candidates:
        if beat.chosen_asset is None:
            beat.chosen_asset = candidates[0]
        beat.alternatives = candidates[1:max_alternatives]
    return candidates


def hunt_for_plan(
    plan: ProjectPlan,
    media_dir: str | Path,
    *,
    local_footage_dir: str | Path | None = None,
    enable_youtube: bool = True,
    enable_photos: bool = True,
    limit_beats: int | None = None,
    progress: Callable[[str], None] = print,
) -> int:
    """Populate candidate assets across beats in `plan` with global anti-repeat."""
    m_root = Path(media_dir)
    l_root = Path(local_footage_dir) if local_footage_dir else None
    state = HunterState()
    # Seed state with any already-approved assets so re-runs don't duplicate them
    for b in plan.beats:
        if b.chosen_asset and b.chosen_asset.qa_status == "approved":
            if b.chosen_asset.media_type == "photo":
                state.register_photo(Path(b.chosen_asset.path), b.chosen_asset.source_url)
            elif b.chosen_asset.source_url.startswith("http"):
                s = b.chosen_asset.source_start_ms // 1000
                e = (b.chosen_asset.source_end_ms or b.chosen_asset.source_start_ms + 8000) // 1000
                state.register_yt_window(b.chosen_asset.source_url, s, e)

    found_count = 0
    targets = plan.beats[:limit_beats] if limit_beats is not None else plan.beats
    for beat in targets:
        if beat.chosen_asset and beat.chosen_asset.qa_status == "approved":
            found_count += 1
            continue
        progress(f"hunting beat {beat.beat_id}/{len(plan.beats)}: {beat.search_queries[:1] or [beat.narration[:45]]}")
        cands = hunt_beat_assets(
            beat,
            m_root,
            state=state,
            local_footage_dir=l_root,
            enable_youtube=enable_youtube,
            enable_photos=enable_photos,
            progress=progress,
        )
        if cands:
            found_count += 1
    return found_count
