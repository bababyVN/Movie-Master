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
import re
import time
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
PHOTO_PAUSE_S = 1.0
MIN_SPEED_BPS = 100 << 10  # a download slower than this over STALL_WINDOW_S is abandoned
STALL_WINDOW_S = 60
VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".mpeg", ".mpg", ".m4v", ".webm")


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


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", unescape(text).lower()).split())


def _safe_name(text: str, limit: int = 120) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", unescape(text))
    return re.sub(r"\s+", " ", text).strip(" .")[:limit].strip(" .") or "untitled"


class Http:
    def __init__(self, pause_s: float = 0.4, timeout_s: float = 60):
        self.pause_s, self.timeout_s, self._last = pause_s, timeout_s, 0.0

    def _wait(self) -> None:
        gap = self.pause_s - (time.monotonic() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.monotonic()

    def json(self, url: str, params: dict | None = None) -> dict:
        if params:
            url += "?" + urllib.parse.urlencode(params, doseq=True)
        last = ""
        for attempt in range(3):
            self._wait()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    return json.loads(r.read().decode("utf-8"))
            except Exception as exc:  # network hiccups: retry a couple of times
                last = str(exc)
                time.sleep(2 * (attempt + 1))
        raise FetchError(f"request failed: {url[:120]} ({last})")

    def download(self, url: str, dest: Path, max_bytes: int, progress: Callable[[str], None] | None = None) -> int:
        """Download with polite retries: HTTP 429 / 503 wait (Retry-After if given) and try again."""
        import urllib.error
        for attempt in range(5):
            try:
                return self._download_once(url, dest, max_bytes, progress)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 503) or attempt == 4:
                    raise FetchError(f"HTTP {exc.code}") from exc
                wait = exc.headers.get("Retry-After", "")
                wait_s = int(wait) if wait.isdigit() else 15 * (attempt + 1)
                if wait_s > 120:
                    raise RateLimited(f"the server asks to wait {wait_s // 60} min") from exc
                if progress:
                    progress(f"  server busy, waiting {wait_s}s ...")
                time.sleep(min(wait_s, 120))
        raise FetchError("download failed")

    def _download_once(self, url: str, dest: Path, max_bytes: int, progress: Callable[[str], None] | None) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        self._wait()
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


def _ia_search(http: Http, query: str, rows: int = 25) -> list[dict]:
    data = http.json("https://archive.org/advancedsearch.php",
                     {"q": query, "fl[]": ["identifier", "title", "year", "date", "licenseurl", "downloads"],
                      "rows": rows, "output": "json"})
    return data.get("response", {}).get("docs", [])


def _title_query(title: str) -> str:
    return 'title:("' + re.sub(r'["\\]', " ", title).strip() + '")'


_NOT_THE_FILM = re.compile(r"\b(review|reviews|making of|making off|clip|clips|extrait|scene|scenes|taping|reaction|"
                           r"tribute|explained|analysis|re imagined|remake|parody|podcast|commentary|audio|radio)\b")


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


def search_newsreels(http: Http, event: EventNeed, limit: int = 2, people: list[str] | None = None) -> list[Found]:
    """Universal Newsreels for an event: its keywords first; if nothing, a person named in the event + year."""
    words = re.sub(r'["\\()]', " ", event.newsreel_query or event.what).split()
    if not words:
        return []
    years = f" AND year:[{event.year - 1} TO {event.year + 1}]" if event.year else ""
    queries = ["(" + " AND ".join(words[:4]) + ")"]
    named = [p for p in people or [] if _norm(p) and f" {_norm(p)} " in f" {_norm(event.what)} "]
    queries += [f'"{p}"' for p in named[:2]]
    docs: list[dict] = []
    for q in queries:
        docs = _ia_search(http, f"{q} AND collection:(universal_newsreels){years}", rows=limit * 3)
        if docs:
            break
    out = []
    for d in docs:
        year = _item_year(d)
        status, licence = archive_licence(d.get("licenseurl"), year)
        out.append(Found("newsreel", event.what, str(d.get("title") or d["identifier"]),
                         f"https://archive.org/details/{d['identifier']}", licence, status, year, d["identifier"]))
        if len(out) >= limit:
            break
    return out


def pick_archive_file(http: Http, found: Found, max_bytes: int) -> bool:
    """Choose the best video file of the item (highest resolution, original first) under max_bytes."""
    data = http.json(f"https://archive.org/metadata/{found.identifier}")
    files = []
    for f in data.get("files", []):
        name, fmt = f.get("name", ""), str(f.get("format", ""))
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
    found.size = size
    found.title = found.title or name
    return True


# ------------------------------------------------------------------ YouTube trailers (opt-in)
YOUTUBE_LICENCE = "YouTube - used under fair use, the user is responsible"


def pick_youtube_trailer(entries: list[dict], film: FilmNeed) -> dict | None:
    """Best search result: the film's name and 'trailer' in the title, no other year, 1-6 minutes long."""
    key = _norm(film.title)
    best, best_rank = None, None
    for e in entries:
        title = _norm(str(e.get("title") or ""))
        duration = float(e.get("duration") or 0)
        if f" {key} " not in f" {title} " or "trailer" not in title or not 45 <= duration <= 360:
            continue
        if _NOT_THE_FILM.search(title.replace(key, " ")) or re.search(r"\b(fan made|fanmade|concept|ai generated|4k remaster(ed)? comparison)\b", title):
            continue
        years = [int(y) for y in re.findall(r"\b(?:18|19|20)\d\d\b", title)]
        if film.year and years and all(abs(y - film.year) > 1 for y in years):
            continue  # a remake's trailer
        rank = (bool(film.year and film.year in years), "official" in title, int(e.get("view_count") or 0))
        if best_rank is None or rank > best_rank:
            best, best_rank = e, rank
    return best


def search_youtube_trailer(film: FilmNeed) -> Found | None:
    import yt_dlp
    query = f"ytsearch8:{film.title} {film.year or ''} official trailer".strip()
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(query, download=False)
    e = pick_youtube_trailer(info.get("entries") or [], film)
    if not e:
        return None
    url = e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"
    return Found("trailer", film.label, str(e.get("title")), url, YOUTUBE_LICENCE, "youtube", film.year,
                 download_url=url, author=str(e.get("channel") or e.get("uploader") or ""), persons=list(film.people))


def download_youtube(url: str, dest: Path, max_bytes: int) -> int:
    """Video only (the editor never uses source audio), H.264 up to 1080p when available."""
    import yt_dlp
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.with_suffix("")
    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "outtmpl": str(stem) + ".%(ext)s",
            "format": "bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]/b[height<=1080]/b",
            "max_filesize": max_bytes, "retries": 3, "overwrites": False}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            saved = Path(ydl.prepare_filename(info))
    except Exception as exc:
        if "403" not in str(exc):
            raise
        time.sleep(5)  # YouTube sometimes refuses one format: try the plain combined format once
        with yt_dlp.YoutubeDL({**opts, "format": "b[height<=1080]/b"}) as ydl:
            info = ydl.extract_info(url, download=True)
            saved = Path(ydl.prepare_filename(info))
    if not saved.exists():
        raise FetchError("YouTube download produced no file")
    return saved.stat().st_size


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
                found = search_youtube_trailer(film)
            except Exception as exc:  # yt-dlp raises its own error types
                progress(f"youtube: {film.label}: search failed ({str(exc)[:120]})")
                continue
            if found is None:
                progress(f"youtube: {film.label}: no matching trailer")
                continue
            dest = root / n.folder / (_safe_name(film.label) + " - trailer.mp4")
            try:
                progress(f"youtube: {film.label} <- '{found.title[:70]}'")
                download_youtube(found.download_url, dest, max_file_mb << 20)
            except Exception as exc:
                progress(f"youtube: {film.label}: download failed ({str(exc)[:120]})")
                continue
            saved = next(iter(sorted(dest.parent.glob(_glob_escape(dest.stem) + ".*"))), dest)
            found.file = str(saved.relative_to(root))
            Path(str(saved) + ".json").write_text(json.dumps(
                {"persons": found.persons, "source": found.page_url, "licence": found.licence, "author": found.author,
                 "searched_for": film.label, "chapter": n.label}, indent=1, ensure_ascii=False), encoding="utf-8")
            _append_credit(credits, n, found)
            stock.setdefault(n.folder, FolderStock()).videos.append((film.title, film.year, 0))
            out.append(found)
            time.sleep(2)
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


def search_photos(http: Http, query: str, people: list[str], limit: int = 6, min_side: int = 600,
                  latest_year: int | None = None) -> list[Found]:
    """Photos for one search. When the search is a person's name, only photos labelled with that full name
    are kept. latest_year drops photos dated well after the story (Kirk Douglas in 2011 for a 1960 story)."""
    person_query = next((p for p in people if _norm(p) == _norm(query)), None)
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
        year = _photo_year(title, _strip_html((meta.get("DateTimeOriginal") or {}).get("value", "")))
        if latest_year and year and year > latest_year:
            continue
        persons = people_in(title + " " + description, people)
        if person_query and person_query not in persons:
            continue  # a search for a person must return that person
        out.append(Found("photo", query, title, info.get("descriptionurl", ""), licence, "ok", year,
                         download_url=url, author=author, persons=persons))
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


def take_stock(root: Path, probe: Callable[[Path], int] | None = None) -> dict[str, FolderStock]:
    """Per first-level folder ('' = files directly in the root): videos with durations, photo count."""
    from ..library.db import parse_title_year
    from ..media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, probe_source

    def default_probe(p: Path) -> int:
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


def _target(root: Path, folder: str, found: Found, ext: str) -> Path:
    if found.kind == "photo":
        return root / folder / "photos" / (_safe_name(Path(found.title).stem) + ext)
    if found.kind in ("film", "trailer"):
        need = re.sub(r"\s*\(\d{4}\)$", "", found.need)
        name = f"{need} ({found.year})" if found.year else need
        return root / folder / (_safe_name(name) + (" - trailer" if found.kind == "trailer" else "") + ext)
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
            if commons_blocked:
                break
            try:
                items += search_photos(http, q, n.people, settings.photos_per_query, latest_year=latest)
            except FetchError as exc:
                if "429" in str(exc):
                    commons_blocked = photos_blocked = True
                    progress("sources: Wikimedia Commons is rate limiting this computer: photo search skipped for "
                             "this run - run the same command again in an hour")
                else:
                    progress(f"sources: {n.label}: {exc}")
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
            if f.kind == "photo" and photos_blocked:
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
                    time.sleep(PHOTO_PAUSE_S)
                progress(f"sources: downloading {f.kind} '{f.title[:70]}'" + (f" ({f.size >> 20} MB)" if f.size else ""))
                spent += http.download(f.download_url, dest, max_file, progress)
                f.file = str(dest.relative_to(root))
                Path(str(dest) + ".json").write_text(json.dumps(
                    {"persons": f.persons, "source": f.page_url, "licence": f.licence, "author": f.author,
                     "searched_for": f.need, "chapter": n.label}, indent=1, ensure_ascii=False), encoding="utf-8")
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
