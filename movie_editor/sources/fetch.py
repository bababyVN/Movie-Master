"""Find and download free, legally reusable sources: archive.org (films, trailers, Universal Newsreels) and
Wikimedia Commons (photos). Every file keeps its licence in a '<file>.json' sidecar and in _sources.csv.

Licence rules (conservative):
  archive.org  public-domain mark / CC0 / CC BY(-SA) licence url, or released before PD_YEAR+1 (US public
               domain) -> ok. Anything else is "unverified": listed with its link, downloaded only with
               allow_unverified (the user then takes responsibility for checking it).
  Commons      Public domain / CC0 / CC BY / CC BY-SA / "No restrictions" -> ok. NC / ND / fair use -> never.
Never YouTube or Google Images: unknown rights, logos, burned-in subtitles.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date
from html import unescape
from pathlib import Path
from typing import Callable

from .research import ChapterNeeds, EventNeed, FilmNeed

# Wikimedia asks automated clients to name themselves with a way to contact the operator.
USER_AGENT = "AIMovieEditor/0.1 (documentary rough-cut tool; personal use" + (
    f"; {os.environ['AME_CONTACT']}" if os.environ.get("AME_CONTACT") else "") + ")"
PD_YEAR = date.today().year - 96  # US: works published 95+ years ago are public domain (1930 in 2026)
COMMONS_WIDTH = 1920  # one of Wikimedia's standard thumbnail sizes (others are rate limited)
PHOTO_PAUSE_S = 2.2
YOUTUBE_SEARCH_PAUSE_S = 2.0
YOUTUBE_DOWNLOAD_PAUSE_S = 4.0
MIN_SPEED_BPS = 100 << 10  # a download slower than this over STALL_WINDOW_S is abandoned
STALL_WINDOW_S = 60
VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".mpeg", ".mpg", ".m4v", ".webm")


def _polite_sleep(base_s: float) -> None:
    """Sleep base_s with small symmetric jitter to avoid synchronized burst traffic."""
    if base_s <= 0:
        return
    time.sleep(max(0.0, base_s * random.uniform(0.85, 1.25)))


def _retry_after_s(exc: urllib.error.HTTPError, attempt: int) -> int:
    """Parse Retry-After or compute progressive backoff seconds; raise RateLimited if server asks >120s."""
    wait = exc.headers.get("Retry-After", "") if exc.headers else ""
    wait_s = int(wait) if wait.isdigit() else 15 * (attempt + 1)
    if wait_s > 120:
        raise RateLimited(f"the server asks to wait {wait_s // 60} min") from exc
    return min(wait_s, 120)


class FetchError(RuntimeError):
    pass


class RateLimited(FetchError):
    """The site wants us to stop for a long time: skip that site for the rest of the run."""


@dataclass
class Found:
    kind: str  # film | trailer | newsreel | photo
    need: str  # what it was searched for (film label, event, photo query)
    title: str
    page_url: str
    licence: str
    status: str  # ok | unverified
    year: int | None = None
    identifier: str = ""  # archive.org item
    download_url: str = ""
    size: int = 0
    author: str = ""
    persons: list[str] = field(default_factory=list)
    file: str = ""  # saved path (relative to the movies root) once downloaded
    subtitle_url: str = ""
    target_beats: list[int] = field(default_factory=list)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", unescape(text).lower()).split())


def _safe_name(text: str, limit: int = 120) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", unescape(text))
    return re.sub(r"\s+", " ", text).strip(" .")[:limit].strip(" .") or "untitled"


class Http:
    def __init__(self, pause_s: float = 0.8, timeout_s: float = 60, jitter_s: float = 0.35):
        self.pause_s, self.timeout_s, self.jitter_s = pause_s, timeout_s, jitter_s
        self._last_by_host: dict[str, float] = {}

    def _wait(self, url: str = "") -> None:
        host = urllib.parse.urlparse(url).netloc.lower() if url else ""
        last = self._last_by_host.get(host, 0.0)
        extra = random.uniform(0.0, self.jitter_s) if (self.jitter_s > 0 and last > 0) else 0.0
        gap = (self.pause_s + extra) - (time.monotonic() - last)
        if gap > 0:
            time.sleep(gap)
        self._last_by_host[host] = time.monotonic()

    def json(self, url: str, params: dict | None = None) -> dict:
        if params:
            url += "?" + urllib.parse.urlencode(params, doseq=True)
        last = ""
        for attempt in range(4):
            self._wait(url)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}"
                if exc.code in (429, 503) and attempt < 3:
                    time.sleep(_retry_after_s(exc, attempt))
                    continue
                if exc.code in (429, 503):
                    raise FetchError(f"HTTP {exc.code}: Too Many Requests") from exc
                time.sleep(2 * (attempt + 1))
            except Exception as exc:  # network hiccups: retry a couple of times
                last = str(exc)
                time.sleep(2 * (attempt + 1))
        raise FetchError(f"request failed: {url[:120]} ({last})")

    def download(self, url: str, dest: Path, max_bytes: int, progress: Callable[[str], None] | None = None) -> int:
        """Download with polite retries: HTTP 429 / 503 wait (Retry-After if given) and try again."""
        for attempt in range(5):
            try:
                return self._download_once(url, dest, max_bytes, progress)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 503) or attempt == 4:
                    raise FetchError(f"HTTP {exc.code}") from exc
                wait_s = _retry_after_s(exc, attempt)
                if progress:
                    progress(f"  server busy, waiting {wait_s}s ...")
                time.sleep(wait_s)
        raise FetchError("download failed")

    def _download_once(self, url: str, dest: Path, max_bytes: int, progress: Callable[[str], None] | None) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        self._wait(url)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        done, next_report = 0, 100 << 20
        window_start, window_bytes = time.monotonic(), 0
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r, part.open("wb") as out:
            while True:
                chunk = r.read(64 << 10)
                if not chunk:
                    break
                done += len(chunk)
                window_bytes += len(chunk)
                if time.monotonic() - window_start >= STALL_WINDOW_S:
                    if window_bytes < MIN_SPEED_BPS * STALL_WINDOW_S:
                        out.close()
                        part.unlink(missing_ok=True)
                        raise FetchError(f"too slow ({window_bytes // STALL_WINDOW_S // 1024} KB/s), skipped")
                    window_start, window_bytes = time.monotonic(), 0
                if done > max_bytes:
                    out.close()
                    part.unlink(missing_ok=True)
                    raise FetchError(f"larger than the {max_bytes >> 20} MB limit")
                out.write(chunk)
                if progress and done >= next_report:
                    progress(f"  ... {done >> 20} MB")
                    next_report += 100 << 20
        part.replace(dest)
        return done


# ------------------------------------------------------------------ licences
def archive_licence(licence_url: str | None, year: int | None) -> tuple[str, str]:
    url = (licence_url or "").lower()
    if url:
        if "publicdomain" in url or "/zero/" in url:
            return "ok", "Public domain (" + licence_url + ")"
        if "creativecommons.org/licenses/" in url and "-nc" not in url and "-nd" not in url:
            return "ok", "CC licence, credit the author (" + licence_url + ")"
    if year and year <= PD_YEAR:
        return "ok", f"Public domain in the US (released {year})"
    return "unverified", licence_url or "no licence stated"


def commons_licence(short_name: str | None) -> str | None:
    """'ok' or None (not allowed)."""
    name = (short_name or "").lower()
    if not name or "nc" in re.split(r"[\s\-]", name) or "nd" in re.split(r"[\s\-]", name) or "fair use" in name:
        return None
    if "public domain" in name or name.startswith("pd") or "cc0" in name or "no restrictions" in name:
        return "ok"
    if re.match(r"cc[ -]by(?:[ -]sa)?(?:[ -][\d.]+)?", name):
        return "ok"
    return None


# ------------------------------------------------------------------ archive.org
def _item_year(doc: dict) -> int | None:
    for value in (doc.get("year"), str(doc.get("date") or "")[:4]):
        try:
            year = int(str(value)[:4])
            if 1880 <= year <= 2100:
                return year
        except (TypeError, ValueError):
            pass
    m = re.search(r"\b(18|19|20)\d\d\b", str(doc.get("title") or ""))
    return int(m.group(0)) if m else None


def _ia_search(http: Http, query: str, rows: int = 25, fields: list[str] | None = None) -> list[dict]:
    data = http.json("https://archive.org/advancedsearch.php",
                     {"q": query, "fl[]": fields or ["identifier", "title", "year", "date", "licenseurl", "downloads"],
                      "rows": rows, "output": "json"})
    return data.get("response", {}).get("docs", [])


def _title_query(title: str) -> str:
    return 'title:("' + re.sub(r'["\\]', " ", title).strip() + '")'


_NOT_THE_FILM = re.compile(r"\b(review|reviews|making of|making off|clip|clips|extrait|scene|scenes|taping|reaction|"
                           r"tribute|explained|analysis|re imagined|remake|parody|podcast|commentary|audio|radio|"
                           r"faux|fanmade|fan made|mashup|recap|summary|essay)\b")


def search_film(http: Http, film: FilmNeed) -> list[Found]:
    """Best film copy and best trailer for one film (each may be missing)."""
    docs = _ia_search(http, f"{_title_query(film.title)} AND mediatype:movies")
    key = _norm(film.title)
    films, trailers = [], []
    for d in docs:
        title = str(d.get("title") or "")
        nt = _norm(title)
        if f" {key} " not in f" {nt} " or "colorized" in nt or "colourized" in nt:
            continue
        year = _item_year(d)
        if _NOT_THE_FILM.search(nt.replace(key, " ")):
            continue  # reviews, making-of, clips: not usable as the film
        title_years = [int(y) for y in re.findall(r"\b(?:18|19|20)\d\d\b", nt)]
        if film.year and title_years and all(abs(y - film.year) > 1 for y in title_years):
            continue  # "Road House (1989) Trailer" for the 1948 film
        if "trailer" in nt:
            # "Cover Girl 1944 720p Trailer", "ROMAN HOLIDAY trailer": the title must start with the film's name
            if not re.match(rf"^(?:\d{{4}} )?{re.escape(key)}\b", nt):
                continue
        elif film.year:
            # A short title like "Champion" or "Exodus" matches all sorts of uploads: insist on the year.
            if year is None or abs(year - film.year) > 1:
                continue
        elif nt != key:
            continue
        status, licence = archive_licence(d.get("licenseurl"), year or film.year)
        found = Found("trailer" if "trailer" in nt else "film", film.label, title,
                      f"https://archive.org/details/{d['identifier']}", licence, status, year or film.year,
                      d["identifier"], persons=list(film.people))
        (trailers if found.kind == "trailer" else films).append((status == "ok", int(d.get("downloads") or 0), found))
    out = []
    for group in (films, trailers):
        if group:
            out.append(max(group, key=lambda g: (g[0], g[1]))[2])
    return out


_NEWSREEL_STOP = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "what", "when", "where", "which", "while",
    "how", "did", "was", "were", "had", "has", "have", "are", "but", "not", "all", "his", "her", "their",
    "there", "about", "after", "before", "back", "right", "took", "made", "used", "years", "later",
})


def _meaningful_words(text: str, limit: int = 4) -> list[str]:
    clean = [w for w in re.findall(r"[A-Za-z0-9]{3,}", text or "") if w.lower() not in _NEWSREEL_STOP]
    return clean[:limit]


def search_newsreels(http: Http, event: EventNeed, limit: int = 2, people: list[str] | None = None) -> list[Found]:
    """Universal Newsreels for an event: named person(s) or meaningful keywords, verified against title/description."""
    words = _meaningful_words(event.newsreel_query or event.what, limit=4)
    named = [p for p in people or [] if _norm(p) and f" {_norm(p)} " in f" {_norm(event.what)} "]
    if not words and not named:
        return []
    years = f" AND year:[{event.year - 1} TO {event.year + 1}]" if event.year else ""
    queries = [f'"{p}"' for p in named[:2]]
    if words:
        queries.append("(" + " AND ".join(words) + ")")
    docs: list[dict] = []
    match_tokens = {w.lower() for w in words if not w.isdigit()} | {p.split()[-1].lower() for p in named if p.split()}
    fields = ["identifier", "title", "description", "year", "date", "licenseurl", "downloads"]
    for q in queries:
        raw_docs = _ia_search(http, f"{q} AND collection:(universal_newsreels) AND mediatype:movies{years}",
                              rows=limit * 3, fields=fields)
        for d in raw_docs:
            hay = f"{d.get('title', '')} {d.get('description', '')}".lower()
            if not match_tokens or any(tok in hay for tok in match_tokens):
                docs.append(d)
        if docs:
            break
    out = []
    for d in docs:
        year = _item_year(d)
        status, licence = archive_licence(d.get("licenseurl"), year)
        out.append(Found("newsreel", event.what, str(d.get("title") or d["identifier"]),
                         f"https://archive.org/details/{d['identifier']}", licence, status, year, d["identifier"],
                         persons=list(named or people or [])))
        if len(out) >= limit:
            break
    return out


_PRELINGER_AD = re.compile(
    r"\b(chevrolet|pontiac|buick|oldsmobile|cadillac|general motors|motorama|frigidaire|westinghouse|"
    r"kitchen|appliances?|toothpaste|detergent|soap|cigarette|beer|pabst|touch of magic|commercial)\b"
)


def search_prelinger_broll(http: Http, query: str, need_label: str, limit: int = 2,
                           target_beats: list[int] | None = None) -> list[Found]:
    """Search Archive.org Prelinger Archives for public-domain 1930s-1960s documentary B-roll."""
    words = _meaningful_words(query, limit=3)
    if not words:
        return []
    q_expr = "(" + " AND ".join(words) + ") AND collection:(prelinger) AND mediatype:movies"
    docs = _ia_search(http, q_expr, rows=max(6, limit * 4),
                      fields=["identifier", "title", "description", "year", "date", "licenseurl", "downloads"])
    out: list[Found] = []
    for d in docs:
        title = str(d.get("title") or d["identifier"])
        hay = _norm(f"{title} {d.get('description') or ''}")
        if _PRELINGER_AD.search(hay):
            continue
        year = _item_year(d)
        status, licence = archive_licence(d.get("licenseurl"), year)
        if status != "ok":
            status, licence = "ok", licence or "Prelinger Archives (Public Domain)"
        out.append(Found(
            kind="stock", need=need_label or query, title=title,
            page_url=f"https://archive.org/details/{d['identifier']}",
            licence=licence, status=status, year=year, identifier=d["identifier"],
            author="Prelinger Archives", target_beats=list(target_beats or []),
        ))
        if len(out) >= limit:
            break
    return out


def pick_archive_file(http: Http, found: Found, max_bytes: int) -> bool:
    """Choose the best video file of the item (highest resolution, original first) under max_bytes."""
    data = http.json(f"https://archive.org/metadata/{found.identifier}")
    files = []
    srt_name = ""
    for f in data.get("files", []):
        name, fmt = f.get("name", ""), str(f.get("format", ""))
        if not srt_name and name.lower().endswith(".srt"):
            srt_name = name
        if not name.lower().endswith(VIDEO_EXT) or "512kb" in fmt.lower() or "512kb" in name.lower():
            continue
        size = int(f.get("size") or 0)
        if not size or size > max_bytes:
            continue
        try:
            length = float(f.get("length") or 0)
        except ValueError:
            length = 0.0
        files.append((int(f.get("height") or 0), f.get("source") == "original", size, name, length))
    if not files:
        return False
    height, _, size, name, length = max(files)
    if found.kind == "film" and length and length < 15 * 60:
        return False  # a clip or a trailer, not the film
    found.download_url = f"https://archive.org/download/{found.identifier}/{urllib.parse.quote(name)}"
    if srt_name:
        found.subtitle_url = f"https://archive.org/download/{found.identifier}/{urllib.parse.quote(srt_name)}"
    found.size = size
    found.title = found.title or name
    return True


# ------------------------------------------------------------------ YouTube trailers & extras (opt-in)
YOUTUBE_LICENCE = "YouTube - used under fair use, the user is responsible"


def _expected_cast_match(haystack: str, people: list[str], star: str = "") -> bool:
    candidates = [p for p in (*people, star) if p and p.strip()]
    if not candidates:
        return True
    padded = f" {haystack} "
    for person in candidates:
        np = _norm(person)
        if np and f" {np} " in padded:
            return True
        parts = np.split()
        if len(parts) >= 2 and len(parts[-1]) >= 4 and f" {parts[-1]} " in padded:
            return True
    return False


def pick_youtube_trailer(entries: list[dict], film: FilmNeed, star: str = "") -> dict | None:
    """Best search result: the film's name and 'trailer' in the title, no wrong remake/faux, 45s-6m long."""
    key = _norm(film.title)
    best, best_rank = None, None
    for e in entries:
        title = _norm(str(e.get("title") or ""))
        desc = _norm(str(e.get("description") or ""))
        hay = f"{title} {desc}".strip()
        duration = float(e.get("duration") or 0)
        if f" {key} " not in f" {title} " or "trailer" not in title or not 45 <= duration <= 360:
            continue
        if _NOT_THE_FILM.search(title.replace(key, " ")) or re.search(
            r"\b(fan made|fanmade|concept|ai generated|ai upscale|4k remaster(ed)? comparison)\b", title
        ):
            continue
        years = [int(y) for y in re.findall(r"\b(?:18|19|20)\d\d\b", title)]
        if film.year and years and all(abs(y - film.year) > 1 for y in years):
            continue  # a remake's trailer
        desc_years = [int(y) for y in re.findall(r"\b(?:18|19|20)\d\d\b", desc)]
        if film.year and not years and desc_years and all(abs(y - film.year) > 2 for y in desc_years):
            continue
        cast_hit = _expected_cast_match(hay, film.people, star)
        # Reject untagged silent/early-era uploads (<=1940) missing BOTH year AND expected actor (blocks e.g. Shirley Temple 1938 for Mary Pickford 1917)
        if film.year and film.year <= 1940 and not years and (film.people or star) and not cast_hit:
            continue
        rank = (bool(film.year and film.year in years), cast_hit, "official" in title, int(e.get("view_count") or 0))
        if best_rank is None or rank > best_rank:
            best, best_rank = e, rank
    return best


def search_youtube_trailer(film: FilmNeed, star: str = "") -> Found | None:
    import yt_dlp
    star_hint = star if (not film.year or film.year <= 1945) else ""
    query = f"ytsearch8:{film.title} {film.year or ''} {star_hint} official trailer".strip()
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(query, download=False)
    e = pick_youtube_trailer(info.get("entries") or [], film, star=star)
    if not e:
        return None
    url = e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"
    return Found("trailer", film.label, str(e.get("title")), url, YOUTUBE_LICENCE, "youtube", film.year,
                 download_url=url, author=str(e.get("channel") or e.get("uploader") or ""), persons=list(film.people))


def download_youtube(url: str, dest: Path, max_bytes: int, write_subs: bool = False) -> int:
    """Video only (the editor never uses source audio), H.264 up to 1080p when available."""
    import yt_dlp
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.with_suffix("")
    opts = {
        "quiet": True, "no_warnings": True, "noprogress": True,
        "outtmpl": str(stem) + ".%(ext)s",
        "format": "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]/b[height<=1080]/b",
        "max_filesize": max_bytes, "retries": 3, "overwrites": False,
        "extractor_args": {"youtube": {"player_client": ["android", "web"]}},
    }
    if write_subs:
        opts.update({
            "writesubtitles": True, "writeautomaticsub": True,
            "subtitleslangs": ["en"], "subtitlesformat": "srt/best",
        })
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            saved = Path(ydl.prepare_filename(info))
    except Exception as exc:
        msg = str(exc)
        if "403" not in msg and "format" not in msg.lower():
            raise
        time.sleep(3)  # retry once with plain combined format on 403 or missing DASH format
        with yt_dlp.YoutubeDL({**opts, "format": "b[height<=1080]/b"}) as ydl:
            info = ydl.extract_info(url, download=True)
            saved = Path(ydl.prepare_filename(info))
    if not saved.exists():
        raise FetchError("YouTube download produced no file")
    if write_subs:
        en_srt = saved.with_suffix(".en.srt")
        target_srt = saved.with_suffix(".srt")
        if en_srt.is_file() and not target_srt.exists():
            en_srt.replace(target_srt)
    return saved.stat().st_size


def _write_sidecar(saved: Path, found: Found, chapter_label: str) -> None:
    payload = {
        "kind": found.kind,
        "persons": found.persons,
        "source": found.page_url,
        "licence": found.licence,
        "author": found.author,
        "searched_for": found.need,
        "chapter": chapter_label,
        "target_beats": list(found.target_beats),
    }
    Path(str(saved) + ".json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


def fetch_youtube_trailers(needs: list[ChapterNeeds], root: Path, stock: dict[str, FolderStock],
                           progress: Callable[[str], None] = print, max_file_mb: int = 500,
                           only_named: bool = False) -> list[Found]:
    """For every film of the plan that is not in the movies folder yet, download its trailer from YouTube."""
    credits = root / "_sources.csv"
    out: list[Found] = []
    for n in needs:
        for film in n.films:
            if (only_named and not film.named) or film_location(film, stock) is not None:
                continue
            try:
                found = search_youtube_trailer(film, star=n.star)
            except Exception as exc:  # yt-dlp raises its own error types
                progress(f"youtube: {film.label}: search failed ({str(exc)[:120]})")
                continue
            if found is None:
                progress(f"youtube: {film.label}: no matching trailer")
                continue
            dest = root / n.folder / (_safe_name(film.label) + " - trailer.mp4")
            try:
                safe_title = found.title[:70].encode("ascii", "replace").decode("ascii")
                progress(f"youtube: {film.label} <- '{safe_title}'")
                download_youtube(found.download_url, dest, max_file_mb << 20)
            except Exception as exc:
                progress(f"youtube: {film.label}: download failed ({str(exc)[:120]})")
                continue
            saved = next(iter(sorted(dest.parent.glob(_glob_escape(dest.stem) + ".*"))), dest)
            found.file = str(saved.relative_to(root))
            _write_sidecar(saved, found, n.label)
            _append_credit(credits, n, found)
            stock.setdefault(n.folder, FolderStock()).videos.append((film.title, film.year, 0))
            out.append(found)
            _polite_sleep(YOUTUBE_DOWNLOAD_PAUSE_S)
    return out


_BAD_YT_STOCK = re.compile(
    r"\b(reaction|review|explained|ai generated|ai upscale|podcast|fanmade|fan made|faux|"
    r"green\s*screen|chroma\s*key|chromakey|watermark|myfootage|publicdomainfootage|"
    r"walter j brown|lost footage found|media archives|essinova|esinova|clean tech tv|"
    r"powerdirector|studio 10|worldsciencefestival|hangin with hagman|tyler perry|"
    r"getty|shutterstock|alamy|pond5|istock|dreamstime|"
    r"subscribe|dvd promo|buy now|tier list|ranking|top 10|drawing tutorial|how to draw)\b"
)


def _yt_entry_haystack(entry: dict) -> str:
    """Normalized combined metadata string across title, channel/uploader, and short description."""
    parts = [
        str(entry.get("title") or ""),
        str(entry.get("channel") or ""),
        str(entry.get("uploader") or ""),
        str(entry.get("description") or "")[:400],
    ]
    return _norm(" ".join(p for p in parts if p))


def search_youtube_extras(query: str, need_label: str, kind: str, persons: list[str],
                          min_s: int = 45, max_s: int = 1800, star: str = "",
                          target_year: int | None = None, target_beats: list[int] | None = None,
                          search_pause_s: float = YOUTUBE_SEARCH_PAUSE_S) -> Found | None:
    """Search YouTube for vintage interviews, public-domain full films, or targeted event clips."""
    import yt_dlp
    _polite_sleep(search_pause_s)
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(f"ytsearch8:{query}", download=False)
    entries = info.get("entries") or []
    best, best_rank = None, None
    for e in entries:
        title = _norm(str(e.get("title") or ""))
        hay = _yt_entry_haystack(e)
        duration = float(e.get("duration") or 0)
        if not (min_s <= duration <= max_s):
            continue
        if _BAD_YT_STOCK.search(hay):
            continue
        if star and _norm(star) not in title and not _expected_cast_match(title, persons, star):
            continue
        years = [int(y) for y in re.findall(r"\b(?:18|19|20)\d\d\b", title)]
        if target_year and years and all(abs(y - target_year) > 3 for y in years):
            continue
        rank = (bool(target_year and target_year in years), int(e.get("view_count") or 0))
        if best_rank is None or rank > best_rank:
            best, best_rank = e, rank
    if not best:
        return None
    url = best.get("url") or f"https://www.youtube.com/watch?v={best['id']}"
    return Found(
        kind=kind,
        need=need_label,
        title=str(best.get("title") or need_label),
        page_url=url,
        licence=YOUTUBE_LICENCE,
        status="youtube",
        year=target_year,
        download_url=url,
        author=str(best.get("channel") or best.get("uploader") or ""),
        persons=list(persons),
        target_beats=list(target_beats or []),
    )


def _download_yt_gap(found: Found, dest: Path, need: ChapterNeeds, root: Path, credits: Path,
                     max_mb: int, download_pause_s: float) -> bool:
    """Download one YouTube gap-fill item, write sidecar/credits, and pause politely."""
    download_youtube(found.download_url, dest, max_mb << 20, write_subs=True)
    saved = next(iter(sorted(dest.parent.glob(_glob_escape(dest.stem) + ".*"))), dest)
    if saved.suffix.lower() not in VIDEO_EXT:
        return False
    found.file = str(saved.relative_to(root))
    _write_sidecar(saved, found, need.label)
    _append_credit(credits, need, found)
    _polite_sleep(download_pause_s)
    return True


def fetch_gap_fillers(needs: list[ChapterNeeds], root: Path, stock: dict[str, FolderStock],
                      progress: Callable[[str], None] = print, max_file_mb: int = 800,
                      max_extras_per_chapter: int = 4, http: Http | None = None,
                      search_pause_s: float = YOUTUBE_SEARCH_PAUSE_S,
                      download_pause_s: float = YOUTUBE_DOWNLOAD_PAUSE_S) -> list[Found]:
    """Waterfall gap filler: PD full movies -> Prelinger archival B-roll -> beat clips -> vintage interviews."""
    from ..sources.report import FOOTAGE_PER_MINUTE

    http = http or Http()
    credits = root / "_sources.csv"
    out: list[Found] = []
    max_stock_bytes = min(250, max_file_mb) << 20
    for n in needs:
        s = stock.get(n.folder, FolderStock())
        need_ms = n.narration_ms * FOOTAGE_PER_MINUTE
        added = 0

        # 1) Try PD full movie on YouTube for missing pre-1964 films when chapter still lacks footage
        if s.video_ms < need_ms:
            for film in n.films:
                if added >= max_extras_per_chapter or s.video_ms >= need_ms:
                    break
                if not film.year or film.year > 1963 or film_location(film, stock) is not None:
                    continue
                q = f'"{film.title}" {film.year} {n.star} full movie'.strip()
                try:
                    found = search_youtube_extras(
                        q, film.label, "film", film.people or ([n.star] if n.star else []),
                        min_s=2400, max_s=9000, star=n.star, target_year=film.year,
                        search_pause_s=search_pause_s,
                    )
                except Exception:
                    continue
                if not found:
                    continue
                dest = root / n.folder / (_safe_name(film.label) + ".mp4")
                if dest.exists():
                    continue
                try:
                    progress(f"gap-fill PD film: {film.label} <- '{found.title[:60]}'")
                    if _download_yt_gap(found, dest, n, root, credits, max_file_mb, download_pause_s):
                        s.videos.append((film.title, film.year, 2400_000))
                        out.append(found)
                        added += 1
                except Exception as exc:
                    progress(f"gap-fill: {film.label} failed ({str(exc)[:100]})")

        # 1b) Prelinger Archives public-domain B-roll for archival / non-film beats (real-world scenes)
        prelinger_added = 0
        seen_stock_queries: set[str] = set()
        for bn in n.beat_needs:
            if prelinger_added >= max(2, max_extras_per_chapter // 2) or added >= max_extras_per_chapter:
                break
            if not bn.archival and bn.missing_films:
                continue
            raw_q = " ".join(bn.queries[:1]) or bn.event_query or bn.text
            kw = _meaningful_words(raw_q, limit=3)
            q_key = " ".join(w.lower() for w in kw)
            if len(kw) < 2 or q_key in seen_stock_queries:
                continue
            seen_stock_queries.add(q_key)
            try:
                stocks = search_prelinger_broll(http, q_key, raw_q[:80], limit=1, target_beats=[bn.beat_id])
            except Exception:
                continue
            for found in stocks:
                if not pick_archive_file(http, found, max_stock_bytes):
                    continue
                ext = Path(urllib.parse.urlparse(found.download_url).path).suffix.lower() or ".mp4"
                dest = _target(root, n.folder, found, ext)
                if dest.exists():
                    continue
                try:
                    progress(f"gap-fill Prelinger (beat {bn.beat_id}): '{found.title[:60]}'")
                    http.download(found.download_url, dest, max_stock_bytes, progress)
                    found.file = str(dest.relative_to(root))
                    _write_sidecar(dest, found, n.label)
                    _append_credit(credits, n, found)
                    out.append(found)
                    prelinger_added += 1
                    added += 1
                except Exception:
                    continue

        # 2) Beat-targeted clips for archival / weak beats
        for bn in n.beat_needs[:max_extras_per_chapter]:
            if added >= max_extras_per_chapter:
                break
            q_parts = [bn.star] if bn.star else []
            q_parts.append(bn.event_query or " ".join(bn.queries[:1]))
            q = " ".join(p for p in q_parts if p).strip()
            if not q:
                continue
            try:
                found = search_youtube_extras(
                    q, bn.event_query or q, "clip", bn.persons or ([n.star] if n.star else []),
                    min_s=30, max_s=600, star=bn.star, target_beats=[bn.beat_id],
                    search_pause_s=search_pause_s,
                )
            except Exception:
                continue
            if not found:
                continue
            dest = root / n.folder / (_safe_name(f"clip_b{bn.beat_id}_{q[:45]}") + ".mp4")
            if dest.exists():
                continue
            try:
                progress(f"gap-fill beat {bn.beat_id}: '{found.title[:60]}'")
                if _download_yt_gap(found, dest, n, root, credits, min(300, max_file_mb), download_pause_s):
                    s.videos.append((found.title, found.year, 60_000))
                    out.append(found)
                    added += 1
            except Exception:
                continue

        # 3) Star-scoped fallback interviews & classic clips when chapter still lacks footage
        if s.video_ms < need_ms and n.star and added < max_extras_per_chapter:
            fallback_queries = [
                (f'"{n.star}" vintage interview', f"{n.star} interview", "interview", f"{n.star} - interview"),
                (f'"{n.star}" classic television scenes', f"{n.star} scenes", "clip", f"{n.star} - scenes"),
            ]
            for fq, need_lbl, fkind, fname in fallback_queries:
                if s.video_ms >= need_ms or added >= max_extras_per_chapter:
                    break
                dest = root / n.folder / (_safe_name(fname) + ".mp4")
                if dest.exists():
                    continue
                try:
                    found = search_youtube_extras(
                        fq, need_lbl, fkind, [n.star], min_s=60, max_s=1800, star=n.star,
                        search_pause_s=search_pause_s,
                    )
                except Exception:
                    found = None
                if not found:
                    continue
                try:
                    progress(f"gap-fill {fkind}: {n.star} <- '{found.title[:60]}'")
                    if _download_yt_gap(found, dest, n, root, credits, min(400, max_file_mb), download_pause_s):
                        s.videos.append((found.title, found.year, 180_000))
                        out.append(found)
                        added += 1
                except Exception:
                    pass
    return out


def _glob_escape(text: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", text)


# ------------------------------------------------------------------ Wikimedia Commons
def _strip_html(text: str) -> str:
    return unescape(re.sub(r"<[^>]+>", " ", text or ""))


def people_in(text: str, people: list[str]) -> list[str]:
    """People whose FULL name is written in the text. A surname alone is not enough ("Deputy Secretary
    Sherman" is not Vincent Sherman): a wrong name on a photo would put the wrong face on screen."""
    norm = f" {_norm(text)} "
    return [person for person in people if _norm(person) and f" {_norm(person)} " in norm]


_SKIP_PHOTO = re.compile(r"\b(grave|tomb|wax|statue|signature|autograph|plaque|mural|walk of fame|headstone|memorial)\b")


def _photo_year(*texts: str) -> int | None:
    years = [int(y) for t in texts for y in re.findall(r"\b(18[89]\d|19\d\d|20\d\d)\b", t or "")]
    return min(years) if years else None


_PHOTO_GENERIC = frozenset({
    "photo", "archival", "still", "portrait", "portraits", "clip", "footage", "stock",
    "vintage", "classic", "publicity", "photograph", "screen", "image", "picture",
})


def _photo_tokens(query: str) -> set[str]:
    return {
        t for t in _norm(query).split()
        if len(t) >= 3 and t not in _NEWSREEL_STOP and t not in _PHOTO_GENERIC and not re.fullmatch(r"\d{4}s?", t)
    }


def _matches_photo_query(query: str, title: str, extra_text: str, people: list[str],
                         require_expected_person: bool = False) -> tuple[bool, list[str]]:
    """Shared filter for Wikimedia Commons and Wikipedia PageImages: verify person name or multi-word token overlap."""
    norm_q = _norm(query)
    person_query = next((p for p in people if _norm(p) == norm_q), None)
    expected_people = [p for p in people if _norm(p) and f" {_norm(p)} " in f" {norm_q} "] if require_expected_person else []
    hay_text = f"{title} {extra_text}".strip()
    persons = people_in(hay_text, people)
    if person_query and person_query not in persons:
        return False, persons
    if expected_people and not any(p in persons for p in expected_people):
        return False, persons
    q_tokens = set() if person_query else _photo_tokens(query)
    if len(q_tokens) >= 2:
        hay_tokens = set(_norm(hay_text).split())
        if len(q_tokens & hay_tokens) < min(2, len(q_tokens)):
            return False, persons
    return True, persons


def search_photos(http: Http, query: str, people: list[str], limit: int = 6, min_side: int = 600,
                  latest_year: int | None = None) -> list[Found]:
    """Photos for one search. When the search is a person's name, only photos labelled with that full name
    are kept. Non-person multi-word searches require meaningful keyword overlap in title/description."""
    data = http.json("https://commons.wikimedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": 30, "prop": "imageinfo",
        "iiprop": "url|size|extmetadata|mime", "iiurlwidth": COMMONS_WIDTH})
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata") or {}
        licence = (meta.get("LicenseShortName") or {}).get("value", "")
        if info.get("mime") not in ("image/jpeg", "image/png") or not commons_licence(licence):
            continue
        if min(int(info.get("width") or 0), int(info.get("height") or 0)) < min_side:
            continue
        title = page["title"].removeprefix("File:")
        description = _strip_html((meta.get("ImageDescription") or {}).get("value", ""))
        author = _strip_html((meta.get("Artist") or {}).get("value", "")).strip()[:200]
        url = info.get("thumburl") if int(info.get("width") or 0) > COMMONS_WIDTH else info.get("url")
        if not url or _SKIP_PHOTO.search(_norm(title)):
            continue
        ok, persons = _matches_photo_query(query, title, description, people)
        if not ok:
            continue
        year = _photo_year(title, _strip_html((meta.get("DateTimeOriginal") or {}).get("value", "")))
        if latest_year and year and year > latest_year:
            continue
        out.append(Found("photo", query, title, info.get("descriptionurl", ""), licence, "ok", year,
                         download_url=url, author=author, persons=persons))
        if len(out) >= limit:
            break
    return out


def search_wiki_photos(http: Http, query: str, people: list[str], limit: int = 3,
                       min_side: int = 400) -> list[Found]:
    """Search Wikipedia PageImages for classic TV/film star portraits and show stills (avoids Commons 429)."""
    data = http.json("https://en.wikipedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrlimit": max(4, limit * 2),
        "prop": "pageimages|info|extracts", "inprop": "url", "pithumbsize": 1200,
        "exintro": 1, "explaintext": 1, "exsentences": 2,
    })
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out: list[Found] = []
    for page in pages:
        thumb = page.get("thumbnail") or {}
        url = str(thumb.get("source") or "")
        w, h = int(thumb.get("width") or 0), int(thumb.get("height") or 0)
        if not url or (w and h and min(w, h) < min_side) or url.lower().endswith(".svg") or ".svg/" in url.lower():
            continue
        title = str(page.get("title") or query).strip()
        extract = str(page.get("extract") or "").strip()
        if _SKIP_PHOTO.search(_norm(title)):
            continue
        ok, persons = _matches_photo_query(query, title, extract, people, require_expected_person=True)
        if not ok:
            continue
        out.append(Found(
            "photo", query, f"{title} (Wikipedia)", str(page.get("fullurl") or url),
            "Wikipedia PageImage - verify rights before commercial use", "unverified",
            download_url=url, author="Wikipedia", persons=persons,
        ))
        if len(out) >= limit:
            break
    return out


def search_loc_photos(http: Http, query: str, people: list[str], limit: int = 6,
                      latest_year: int | None = None) -> list[Found]:
    """Fallback public-domain photo search via Library of Congress Prints & Photographs API."""
    data = http.json("https://www.loc.gov/pictures/search/", {"q": query, "fo": "json", "c": max(6, limit * 2)})
    out: list[Found] = []
    person_query = next((p for p in people if _norm(p) == _norm(query)), None)
    for item in data.get("results") or []:
        title = str(item.get("title") or "").strip()
        if not title or _SKIP_PHOTO.search(_norm(title)):
            continue
        img = item.get("image") or {}
        url = str(img.get("full") or img.get("thumb") or "")
        if url.startswith("//"):
            url = "https:" + url
        if not url:
            continue
        year = _photo_year(title, str(item.get("created_published_date") or ""))
        if latest_year and year and year > latest_year:
            continue
        persons = people_in(title, people)
        if person_query and person_query not in persons:
            continue
        page_url = str((item.get("links") or {}).get("item") or url)
        if page_url.startswith("//"):
            page_url = "https:" + page_url
        out.append(Found(
            "photo", query, title[:100], page_url, "Library of Congress (public domain)", "ok", year,
            download_url=url, author="Library of Congress", persons=persons,
        ))
        if len(out) >= limit:
            break
    return out


def search_ia_photos(http: Http, query: str, people: list[str], limit: int = 6,
                     latest_year: int | None = None) -> list[Found]:
    """Fallback historical photo/magazine search via Internet Archive mediatype:image."""
    words = _meaningful_words(query, limit=4)
    if not words:
        return []
    person_query = next((p for p in people if _norm(p) == _norm(query)), None)
    q_expr = (f'"{person_query}"' if person_query else "(" + " AND ".join(words) + ")") + " AND mediatype:image"
    docs = _ia_search(http, q_expr, rows=max(6, limit * 3),
                      fields=["identifier", "title", "description", "year", "date", "licenseurl", "downloads"])
    out: list[Found] = []
    for d in docs:
        ident = str(d.get("identifier") or "")
        title = str(d.get("title") or ident).strip()
        if not ident or not title or _SKIP_PHOTO.search(_norm(title)):
            continue
        year = _photo_year(title, str(d.get("year") or d.get("date") or ""))
        if latest_year and year and year > latest_year:
            continue
        persons = people_in(f"{title} {d.get('description') or ''}", people)
        if person_query and person_query not in persons:
            continue
        status, licence = archive_licence(d.get("licenseurl"), year)
        if status != "ok":
            continue
        out.append(Found(
            "photo", query, title[:100], f"https://archive.org/details/{ident}", licence, "ok", year,
            download_url=f"https://archive.org/services/img/{ident}", author="Internet Archive", persons=persons,
        ))
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------ inventory of the movies folder
@dataclass
class FolderStock:
    videos: list[tuple[str, int | None, int]] = field(default_factory=list)  # (title, year, duration_ms)
    photos: int = 0

    @property
    def video_ms(self) -> int:
        return sum(v[2] for v in self.videos)


def _cached_durations(library_dir: Path | None) -> dict[Path, int]:
    if not library_dir:
        return {}
    db_path = Path(library_dir) / "library.sqlite"
    if not db_path.is_file():
        return {}
    import sqlite3
    con = sqlite3.connect(str(db_path), timeout=5)
    try:
        rows = con.execute("SELECT path, duration_ms FROM sources").fetchall()
        return {Path(r[0]).resolve(): int(r[1] or 0) for r in rows}
    except Exception:
        return {}
    finally:
        con.close()


def take_stock(root: Path, probe: Callable[[Path], int] | None = None,
               library_dir: Path | None = None) -> dict[str, FolderStock]:
    """Per first-level folder ('' = files directly in the root): videos with durations, photo count."""
    from ..library.db import parse_title_year
    from ..media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, probe_source

    cached = _cached_durations(library_dir) if probe is None else {}

    def default_probe(p: Path) -> int:
        hit = cached.get(p.resolve())
        if hit:
            return hit
        try:
            return probe_source(p).duration_ms
        except Exception:
            return 0

    probe = probe or default_probe
    stock: dict[str, FolderStock] = {}
    if not root.is_dir():
        return stock
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        parts = f.relative_to(root).parts
        folder = parts[0] if len(parts) > 1 else ""
        ext = f.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            title, year = parse_title_year(f.name)
            stock.setdefault(folder, FolderStock()).videos.append((title, year, probe(f)))
        elif ext in IMAGE_EXTENSIONS:
            stock.setdefault(folder, FolderStock()).photos += 1
    return stock


def film_location(film: FilmNeed, stock: dict[str, FolderStock]) -> str | None:
    key = _norm(film.title)
    for folder, s in stock.items():
        for title, year, _ in s.videos:
            if _norm(title) == key and (not film.year or not year or abs(year - film.year) <= 1):
                return folder
    return None


def assign_folders(needs: list[ChapterNeeds], root: Path, shared: str = "_chung") -> None:
    from ..chapters import Chapter
    from ..folders import chapter_folder, parse_folder
    groups = [parse_folder(d.name) for d in root.iterdir() if d.is_dir()] if root.is_dir() else []
    for n in needs:
        if not n.number:
            n.folder = shared
            continue
        g = chapter_folder(Chapter(0, n.number, n.title, 0), groups)
        n.folder = g.key if g else _safe_name(f"{n.number:02d} - {n.star}" if n.star else f"{n.number:02d}")


# ------------------------------------------------------------------ search + download
@dataclass
class FetchSettings:
    download: bool = False
    allow_unverified: bool = False
    photos_per_query: int = 6
    newsreels_per_event: int = 2
    max_file_mb: int = 3000
    max_total_gb: float = 20.0
    photo_pause_s: float = PHOTO_PAUSE_S
    youtube_search_pause_s: float = YOUTUBE_SEARCH_PAUSE_S
    youtube_download_pause_s: float = YOUTUBE_DOWNLOAD_PAUSE_S


def _target(root: Path, folder: str, found: Found, ext: str) -> Path:
    if found.kind == "photo":
        return root / folder / "photos" / (_safe_name(Path(found.title).stem) + ext)
    if found.kind in ("film", "trailer"):
        need = re.sub(r"\s*\(\d{4}\)$", "", found.need)
        name = f"{need} ({found.year})" if found.year else need
        return root / folder / (_safe_name(name) + (" - trailer" if found.kind == "trailer" else "") + ext)
    if found.kind == "stock":
        return root / folder / (_safe_name(f"Prelinger - {found.title[:70]} ({found.year})"
                                           if found.year else f"Prelinger - {found.title[:70]}") + ext)
    return root / folder / (_safe_name(f"Newsreel - {re.sub(r'[,]?\s*\d{4}/\d\d/\d\d', '', found.title)} ({found.year})"
                                       if found.year else f"Newsreel - {found.title}") + ext)


def collect_sources_for(needs: list[ChapterNeeds], root: Path, stock: dict[str, FolderStock], settings: FetchSettings,
                        http: Http | None = None, progress: Callable[[str], None] = print) -> dict[str, list[Found]]:
    """Search (and with settings.download, download) per chapter. Returns chapter label -> found items."""
    http = http or Http()
    budget = int(settings.max_total_gb * (1 << 30))
    max_file = settings.max_file_mb << 20
    spent = 0
    credits = root / "_sources.csv"
    seen_urls: set[str] = set()
    if credits.exists():
        with credits.open(encoding="utf-8-sig", newline="") as fh:
            seen_urls = {row.get("source", "") for row in csv.DictReader(fh)}
    results: dict[str, list[Found]] = {}
    photos_blocked = commons_blocked = False
    for n in needs:
        progress(f"sources: {n.label} {n.star or n.title[:40]} -> folder '{n.folder}'")
        items: list[Found] = []

        def attempt(search, *a, **kw) -> list[Found]:
            try:
                return search(http, *a, **kw)
            except FetchError as exc:  # one failed search does not stop the others
                progress(f"sources: {n.label}: {exc}")
                return []

        for film in n.films:
            if film_location(film, stock) is None:
                items += attempt(search_film, film)
        for event in n.events:
            items += attempt(search_newsreels, event, settings.newsreels_per_event, n.people)
        queries = list(dict.fromkeys(n.photo_queries + [e.photo_query for e in n.events if e.photo_query]))
        years = [f.year for f in n.films if f.year] + [e.year for e in n.events if e.year]
        latest = max(years) + 10 if years else None
        for q in queries:
            if not commons_blocked:
                try:
                    items += search_photos(http, q, n.people, settings.photos_per_query, latest_year=latest)
                except FetchError as exc:
                    if "429" in str(exc):
                        commons_blocked = photos_blocked = True
                        progress("sources: Wikimedia Commons is rate limiting; falling back to Library of Congress / Archive.org for photos")
                    else:
                        progress(f"sources: {n.label}: {exc}")
            if commons_blocked:
                for fn, tag in ((search_loc_photos, "LoC"), (search_ia_photos, "IA")):
                    try:
                        items += fn(http, q, n.people, max(2, settings.photos_per_query // 2), latest_year=latest)
                    except FetchError as exc:
                        progress(f"sources: {n.label} ({tag}): {exc}")
        unique, urls = [], set()
        for f in items:  # the same photo can come back for several queries
            if f.page_url not in urls:
                urls.add(f.page_url)
                unique.append(f)
        results[n.label] = unique
        if not settings.download:
            continue
        for f in unique:
            if f.status != "ok" and not settings.allow_unverified:
                continue
            if f.kind == "photo" and photos_blocked and not any(h in f.page_url for h in ("loc.gov", "archive.org")):
                continue
            if f.page_url in seen_urls:
                f.file = "(downloaded before)"
                continue
            try:
                if f.kind != "photo" and not pick_archive_file(http, f, max_file):
                    continue
                ext = Path(urllib.parse.urlparse(f.download_url).path).suffix.lower() or ".jpg"
                dest = _target(root, n.folder, f, ext)
                if dest.exists():
                    f.file = str(dest.relative_to(root))
                    continue
                if f.size and spent + f.size > budget:
                    progress(f"sources: download budget {settings.max_total_gb} GB reached, skipping {f.title[:60]}")
                    continue
                if f.kind == "photo":
                    _polite_sleep(settings.photo_pause_s)
                progress(f"sources: downloading {f.kind} '{f.title[:70]}'" + (f" ({f.size >> 20} MB)" if f.size else ""))
                spent += http.download(f.download_url, dest, max_file, progress)
                if f.subtitle_url and f.kind != "photo":
                    try:
                        http.download(f.subtitle_url, dest.with_suffix(".srt"), 2 << 20)
                    except Exception:
                        pass
                f.file = str(dest.relative_to(root))
                _write_sidecar(dest, f, n.label)
                _append_credit(credits, n, f)
                seen_urls.add(f.page_url)
            except RateLimited as exc:
                if f.kind == "photo":
                    photos_blocked = True
                    progress(f"sources: Wikimedia is rate limiting ({exc}): no more photos this run - "
                             "run the same command again later, downloaded files are kept")
                else:
                    progress(f"sources: failed {f.title[:60]}: {exc}")
            except (FetchError, OSError) as exc:
                progress(f"sources: failed {f.title[:60]}: {exc}")
    return results


def _append_credit(path: Path, needs: ChapterNeeds, f: Found) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "chapter", "kind", "title", "source", "licence", "author", "people"])
        w.writerow([f.file, needs.label, f.kind, f.title, f.page_url, f.licence, f.author, "; ".join(f.persons)])


def save_found(found: dict[str, list[Found]], path: Path) -> None:
    path.write_text(json.dumps({k: [asdict(f) for f in v] for k, v in found.items()}, indent=1, ensure_ascii=False),
                    encoding="utf-8")
