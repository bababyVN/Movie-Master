import csv
import json

from movie_editor.chapters import detect_chapters
from movie_editor.sources.fetch import (FetchSettings, FolderStock, Found, archive_licence, assign_folders,
                                        collect_sources_for, commons_licence, film_location, people_in, search_film,
                                        search_photos, search_wiki_photos, take_stock)
from movie_editor.sources.report import write_report
from movie_editor.sources.research import FilmNeed, load_needs, research_chapters, save_needs
from movie_editor.synthetic import text_to_cues

SCRIPT = """Number 12, Rita Hayworth — The Star Who Fought Columbia Pictures.

Films like Gilda transformed her into a symbol of glamour. Harry Cohn ran Columbia Pictures.

Number 5, Kirk Douglas — The Star Who Challenged Hollywood's Blacklist.

In 1947 the House Un-American Activities Committee investigated Hollywood. Dalton Trumbo was blacklisted."""


class StubHttp:
    def __init__(self, ia_docs=(), commons_pages=(), files=()):
        self.ia_docs, self.commons_pages, self.files = list(ia_docs), list(commons_pages), list(files)
        self.downloads = []

    def json(self, url, params=None):
        if "advancedsearch" in url:
            return {"response": {"docs": self.ia_docs}}
        if "archive.org/metadata" in url:
            return {"files": self.files}
        if "commons" in url:
            return {"query": {"pages": {str(i): p for i, p in enumerate(self.commons_pages)}}}
        raise AssertionError(url)

    def download(self, url, dest, max_bytes, progress=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"data")
        self.downloads.append(url)
        return 4


def _page(title, licence="Public domain", w=1200, h=1500, desc="", date=""):
    return {"title": "File:" + title, "index": 1, "imageinfo": [{
        "mime": "image/jpeg", "width": w, "height": h, "url": "https://upload/" + title, "descriptionurl": "https://commons/" + title,
        "extmetadata": {"LicenseShortName": {"value": licence}, "ImageDescription": {"value": desc},
                        "DateTimeOriginal": {"value": date}, "Artist": {"value": "<a>Someone</a>"}}}]}


def test_licence_rules():
    assert archive_licence("http://creativecommons.org/publicdomain/mark/1.0/", 1953)[0] == "ok"
    assert archive_licence("https://creativecommons.org/licenses/by/3.0/", None)[0] == "ok"
    assert archive_licence("https://creativecommons.org/licenses/by-nc/4.0/", 1950)[0] == "unverified"
    assert archive_licence(None, 1920)[0] == "ok"  # US public domain by age
    assert archive_licence(None, 1946)[0] == "unverified"
    for ok in ("Public domain", "PD-US", "CC0", "CC BY 4.0", "CC BY-SA 3.0 nl", "No restrictions"):
        assert commons_licence(ok) == "ok", ok
    for bad in ("CC BY-NC 2.0", "CC BY-ND 4.0", "Fair use", "", None, "All rights reserved"):
        assert commons_licence(bad) is None, bad


def test_people_need_their_full_name():
    people = ["Vincent Sherman", "Rita Hayworth"]
    assert people_in("Deputy Secretary Sherman meets foreign minister", people) == []
    assert people_in("Rita Hayworth & Glenn Ford in Gilda", people) == ["Rita Hayworth"]


def test_film_search_rejects_wrong_uploads():
    docs = [{"identifier": "kpop", "title": "220907 IVE 'After LIKE' 6th WIN at Show Champion", "downloads": 9000},
            {"identifier": "champ", "title": "Champion (1949)", "year": "1949", "licenseurl": None, "downloads": 10},
            {"identifier": "colour", "title": "Champion 1949 colorized", "year": "1949", "downloads": 99999},
            {"identifier": "tr", "title": "Champion 1949 Trailer", "downloads": 5,
             "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/"},
            {"identifier": "tr2", "title": "Show Champion trailer", "downloads": 50},
            {"identifier": "rev", "title": "Champion (1949) - Movie Review", "year": "1949", "downloads": 99999,
             "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/"},
            {"identifier": "tr3", "title": "Champion (1989) Trailer", "downloads": 99999,
             "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/"}]
    found = search_film(StubHttp(ia_docs=docs), FilmNeed("Champion", 1949, ["Kirk Douglas"]))
    assert [(f.kind, f.identifier, f.status) for f in found] == [("film", "champ", "unverified"), ("trailer", "tr", "ok")]


def test_photo_search_filters_people_era_and_junk():
    pages = [_page("Kirk Douglas 1955.jpg"), _page("Kirk Douglas (2011).jpg", "CC BY-SA 3.0"),
             _page("Kirk Douglas grave.jpg"), _page("Michael Douglas portrait.jpg"),
             _page("Spartacus still.jpg", "CC BY-NC 2.0", desc="Kirk Douglas"), _page("tiny Kirk Douglas.jpg", w=300, h=200)]
    found = search_photos(StubHttp(commons_pages=pages), "Kirk Douglas", ["Kirk Douglas"], latest_year=1970)
    assert [f.title for f in found] == ["Kirk Douglas 1955.jpg"]
    assert found[0].persons == ["Kirk Douglas"]
    # an event search keeps photos without a known person
    found = search_photos(StubHttp(commons_pages=[_page("Hollywood Ten 1947.jpg")]), "Hollywood Ten", ["Kirk Douglas"])
    assert [f.persons for f in found] == [[]]


def test_research_manual_round_trip(tmp_path):
    cues = text_to_cues(SCRIPT)
    chapters = detect_chapters(cues)
    needs, pending, _ = research_chapters(cues, chapters, "manual", tmp_path / "llm")
    assert len(pending) == 2 and [n.star for n in needs] == ["Rita Hayworth", "Kirk Douglas"]
    answer = {"star": "Rita Hayworth", "people": ["Harry Cohn"],
              "films": [{"title": "Gilda", "year": "1946", "people": ["Rita Hayworth"], "named": True},
                        {"title": "Gilda", "year": 1946}, {"title": ""}],
              "events": [{"what": "Suspension", "year": 1951, "newsreel_query": "Rita Hayworth"}],
              "photo_queries": ["Rita Hayworth", "Harry Cohn"]}
    (tmp_path / "llm" / "research_answer_01_ch12.json").write_text("```json\n" + json.dumps(answer) + "\n```", encoding="utf-8")
    needs, pending, _ = research_chapters(cues, chapters, "manual", tmp_path / "llm")
    assert len(pending) == 1
    rita = needs[0]
    assert rita.people == ["Rita Hayworth", "Harry Cohn"]
    assert [f.label for f in rita.films] == ["Gilda (1946)"] and rita.films[0].named
    assert rita.events[0].year == 1951
    save_needs(needs, tmp_path / "plan.json")
    assert load_needs(tmp_path / "plan.json")[0].films[0].label == "Gilda (1946)"


def test_folders_stock_and_download(tmp_path):
    root = tmp_path / "films"
    (root / "07 - Rita Hayworth").mkdir(parents=True)
    (root / "07 - Rita Hayworth" / "Gilda (1946).mkv").write_bytes(b"x")
    (root / "07 - Rita Hayworth" / "a.jpg").write_bytes(b"x")
    cues = text_to_cues(SCRIPT)
    needs, _, _ = research_chapters(cues, detect_chapters(cues), "none", tmp_path / "llm")
    needs[0].films = [FilmNeed("Gilda", 1946), FilmNeed("Cover Girl", 1944)]
    assign_folders(needs, root)
    assert [n.folder for n in needs] == ["07 - Rita Hayworth", "05 - Kirk Douglas"]  # linked by name, not number
    stock = take_stock(root, probe=lambda p: 60_000)
    assert stock["07 - Rita Hayworth"].video_ms == 60_000 and stock["07 - Rita Hayworth"].photos == 1
    assert film_location(needs[0].films[0], stock) == "07 - Rita Hayworth"
    assert film_location(needs[0].films[1], stock) is None

    http = StubHttp(ia_docs=[{"identifier": "cg", "title": "Cover Girl (1944)", "year": "1944", "downloads": 3,
                              "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/"}],
                    commons_pages=[_page("Rita Hayworth 1944.jpg")],
                    files=[{"name": "cg.mp4", "format": "h.264", "size": "1000", "height": "480", "length": "6000"},
                           {"name": "cg_512kb.mp4", "format": "512Kb MPEG4", "size": "10", "height": "240"}])
    found = collect_sources_for(needs[:1], root, stock, FetchSettings(download=True), http, progress=lambda m: None)
    files = sorted(f.file for f in found["ch12"] if f.file)
    assert files == ["07 - Rita Hayworth\\Cover Girl (1944).mp4", "07 - Rita Hayworth\\photos\\Rita Hayworth 1944.jpg"] \
        or files == ["07 - Rita Hayworth/Cover Girl (1944).mp4", "07 - Rita Hayworth/photos/Rita Hayworth 1944.jpg"]
    assert all("512kb" not in u for u in http.downloads)
    side = json.loads((root / "07 - Rita Hayworth" / "photos" / "Rita Hayworth 1944.jpg.json").read_text(encoding="utf-8"))
    assert side["persons"] == ["Rita Hayworth"] and side["licence"] == "Public domain"
    with (root / "_sources.csv").open(encoding="utf-8-sig") as fh:
        assert len(list(csv.DictReader(fh))) == 2
    again = StubHttp(ia_docs=http.ia_docs, commons_pages=http.commons_pages, files=http.files)
    collect_sources_for(needs[:1], root, take_stock(root, probe=lambda p: 1), FetchSettings(download=True), again,
                        progress=lambda m: None)
    assert again.downloads == []  # nothing is downloaded twice
    write_report(needs, take_stock(root, probe=lambda p: 1), found, tmp_path / "r.md", True)
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "Gilda (1946)" in text and "đã tải" in text


def test_youtube_trailer_choice():
    from movie_editor.sources.fetch import pick_youtube_trailer
    entries = [{"id": "a", "title": "Captain Blood (1935) Review", "duration": 200, "view_count": 9e6},
               {"id": "b", "title": "Captain Blood 1960 Trailer", "duration": 120, "view_count": 9e6},
               {"id": "c", "title": "Captain Blood - Full Movie", "duration": 7000},
               {"id": "d", "title": "Captain Blood (1935) Official Trailer - Errol Flynn", "duration": 150, "view_count": 10},
               {"id": "e", "title": "Captain Blood trailer", "duration": 140, "view_count": 5000}]
    assert pick_youtube_trailer(entries, FilmNeed("Captain Blood", 1935))["id"] == "d"
    assert pick_youtube_trailer(entries[:3], FilmNeed("Captain Blood", 1935)) is None


def test_rate_limit_stops_photo_downloads_for_the_run(tmp_path):
    from movie_editor.sources.fetch import RateLimited

    class Limited(StubHttp):
        def download(self, url, dest, max_bytes, progress=None):
            self.downloads.append(url)
            raise RateLimited("wait 10 min")

    root = tmp_path / "films"
    root.mkdir()
    cues = text_to_cues(SCRIPT)
    needs, _, _ = research_chapters(cues, detect_chapters(cues), "none", tmp_path / "llm")
    assign_folders(needs, root)
    http = Limited(commons_pages=[_page("Rita Hayworth 1944.jpg"), _page("Rita Hayworth 1946.jpg")])
    collect_sources_for(needs, root, {}, FetchSettings(download=True), http, progress=lambda m: None)
    assert len(http.downloads) == 1


def test_unverified_items_need_permission(tmp_path):
    root = tmp_path / "films"
    root.mkdir()
    cues = text_to_cues(SCRIPT)
    needs, _, _ = research_chapters(cues, detect_chapters(cues), "none", tmp_path / "llm")
    needs[0].films, needs[0].photo_queries = [FilmNeed("Gilda", 1946)], []
    assign_folders(needs, root)
    http = StubHttp(ia_docs=[{"identifier": "g", "title": "Gilda (1946)", "year": "1946", "downloads": 3}],
                    files=[{"name": "g.mp4", "format": "h.264", "size": "1000", "height": "480", "length": "6000"}])
    found = collect_sources_for(needs[:1], root, {}, FetchSettings(download=True), http, progress=lambda m: None)
    assert http.downloads == [] and found["ch12"][0].status == "unverified"
    collect_sources_for(needs[:1], root, {}, FetchSettings(download=True, allow_unverified=True), http,
                        progress=lambda m: None)
    assert len(http.downloads) == 1


def test_scene_photo_query_requires_meaningful_overlap_and_wiki_fallback():
    pages = [
        _page("Ukrainian Catholic Church.jpg", desc="1960s American church"),
        _page("American family watching television 1965.jpg", desc="family in living room"),
    ]
    found = search_photos(StubHttp(commons_pages=pages), "1960s American family watching television archival photo", [])
    assert [f.title for f in found] == ["American family watching television 1965.jpg"]

    class WikiStub(StubHttp):
        def json(self, url, params=None):
            if "en.wikipedia.org" in url:
                return {"query": {"pages": {
                    "1": {"title": "Larry Hagman", "index": 0, "fullurl": "https://en.wikipedia.org/wiki/Larry_Hagman",
                          "thumbnail": {"source": "https://upload/hagman.jpg", "width": 800, "height": 1000}},
                    "2": {"title": "Dallas logo", "index": 1, "fullurl": "https://en.wikipedia.org/wiki/Dallas",
                          "thumbnail": {"source": "https://upload/logo.svg", "width": 800, "height": 800}},
                }}}
            return super().json(url, params)

    wiki_found = search_wiki_photos(WikiStub(), "Larry Hagman Dallas", ["Larry Hagman"])
    assert len(wiki_found) == 1
    assert wiki_found[0].persons == ["Larry Hagman"]
    assert wiki_found[0].download_url == "https://upload/hagman.jpg"


def test_wiki_and_youtube_reject_watermarks_and_wrong_people(monkeypatch):
    from movie_editor.sources.fetch import Http, RateLimited, _BAD_YT_STOCK, _yt_entry_haystack
    import urllib.error

    # Wrong Wikipedia match ("Robert De Niro" returned for Michael J. Fox) must be filtered out
    class WrongWiki(StubHttp):
        def json(self, url, params=None):
            return {"query": {"pages": {
                "1": {"title": "Robert De Niro", "index": 0, "fullurl": "https://en.wikipedia.org/wiki/Robert_De_Niro",
                      "extract": "American actor born in 1943.",
                      "thumbnail": {"source": "https://upload/deniro.jpg", "width": 800, "height": 1000}},
                "2": {"title": "Michael J. Fox", "index": 1, "fullurl": "https://en.wikipedia.org/wiki/Michael_J._Fox",
                      "extract": "Canadian-American actor known for Family Ties.",
                      "thumbnail": {"source": "https://upload/fox.jpg", "width": 800, "height": 1000}},
            }}}

    wiki = search_wiki_photos(WrongWiki(), "Michael J. Fox Family Ties", ["Michael J. Fox"])
    assert [w.title for w in wiki] == ["Michael J. Fox (Wikipedia)"]

    # Watermark/studio uploader in channel/description must fail _BAD_YT_STOCK even when title looks clean
    watermarked = {"title": "Carroll O'Connor Archie Bunker interview 1978", "uploader": "Walter J. Brown Media Archives", "description": ""}
    modern_talk = {"title": "Alan Alda MASH interview clip", "channel": "Studio 10", "description": "Morning show segment"}
    clean_clip = {"title": "Carroll O'Connor Television Academy 1999", "channel": "Foundation Interviews", "description": "Full archive interview"}
    assert _BAD_YT_STOCK.search(_yt_entry_haystack(watermarked))
    assert _BAD_YT_STOCK.search(_yt_entry_haystack(modern_talk))
    assert not _BAD_YT_STOCK.search(_yt_entry_haystack(clean_clip))

    # Http per-host throttling waits only on repeated same-host requests and raises RateLimited if Retry-After > 120
    slept = []
    monkeypatch.setattr("time.sleep", lambda s: slept.append(s))
    h = Http(pause_s=1.0, jitter_s=0.0)
    h._wait("https://commons.wikimedia.org/w/api.php")
    h._wait("https://archive.org/advancedsearch.php")  # different host: no pause needed
    assert slept == []
    h._wait("https://commons.wikimedia.org/w/api.php")  # same host immediately: sleeps ~1.0s
    assert len(slept) == 1 and slept[0] > 0.5

    class Blocking429:
        def __call__(self, req, timeout=60):
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "300"}, None)

    monkeypatch.setattr("urllib.request.urlopen", Blocking429())
    import pytest
    with pytest.raises(RateLimited):
        h.json("https://commons.wikimedia.org/w/api.php")
