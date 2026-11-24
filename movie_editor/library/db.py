"""SQLite movie library.

Layout:
    <library>/library.sqlite
    <library>/sources/<source_id>/thumbs/*.jpg   (+ later: embeddings.npy, faces.npy)

One writer + many readers: WAL journal, foreign keys on, writes inside BEGIN IMMEDIATE transactions.
Schema changes go through MIGRATIONS (index i migrates schema_version i -> i+1).
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

DB_NAME = "library.sqlite"

MIGRATIONS: list[str] = [
    # 0 -> 1
    """
    CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE sources (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        path TEXT NOT NULL,
        fingerprint TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        year INTEGER,
        duration_ms INTEGER NOT NULL,
        fps TEXT,
        width INTEGER,
        height INTEGER,
        status TEXT NOT NULL DEFAULT 'new',
        stages TEXT NOT NULL DEFAULT '{}',
        created_at REAL NOT NULL
    );
    CREATE TABLE shots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        idx INTEGER NOT NULL,
        start_ms INTEGER NOT NULL,
        end_ms INTEGER NOT NULL,
        flags TEXT NOT NULL DEFAULT '',
        quality REAL NOT NULL DEFAULT 0,
        motion REAL NOT NULL DEFAULT 0,
        scene_group INTEGER NOT NULL DEFAULT 0,
        UNIQUE (source_id, idx)
    );
    CREATE TABLE keyframes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        shot_id INTEGER NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
        source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        t_ms INTEGER NOT NULL,
        thumb_path TEXT NOT NULL,
        emb_row INTEGER
    );
    CREATE INDEX keyframes_source ON keyframes(source_id, t_ms);
    CREATE INDEX keyframes_shot ON keyframes(shot_id);
    CREATE TABLE persons (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE);
    CREATE TABLE face_clusters (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL
    );
    CREATE TABLE faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        keyframe_id INTEGER NOT NULL REFERENCES keyframes(id) ON DELETE CASCADE,
        source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
        score REAL NOT NULL DEFAULT 0,
        emb_row INTEGER,
        cluster_id INTEGER REFERENCES face_clusters(id) ON DELETE SET NULL
    );
    CREATE INDEX faces_source ON faces(source_id);
    CREATE INDEX faces_keyframe ON faces(keyframe_id);
    """,
]
SCHEMA_VERSION = len(MIGRATIONS)

# Stages whose results are derived from keyframes; invalidated when shots/keyframes are replaced.
DEPENDENT_STAGES = ("embeddings", "faces")
UNUSABLE_FLAGS = frozenset({"black", "credits", "short"})


@dataclass(frozen=True)
class Source:
    id: int
    path: str
    fingerprint: str
    title: str
    year: int | None
    duration_ms: int
    fps: str | None
    width: int
    height: int
    status: str
    stages: dict
    created_at: float


@dataclass(frozen=True)
class Shot:
    id: int
    source_id: int
    idx: int
    start_ms: int
    end_ms: int
    flags: frozenset
    quality: float
    motion: float
    scene_group: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def usable(self) -> bool:
        return not (self.flags & UNUSABLE_FLAGS)


@dataclass(frozen=True)
class Keyframe:
    id: int
    shot_id: int
    source_id: int
    t_ms: int
    thumb_path: str  # relative to library root, forward slashes
    emb_row: int | None


@dataclass(frozen=True)
class Face:
    id: int
    keyframe_id: int
    source_id: int
    x: float
    y: float
    w: float
    h: float
    score: float
    emb_row: int | None
    cluster_id: int | None


@dataclass
class ShotRecord:
    """Shot as produced by indexing (before DB ids exist)."""
    idx: int
    start_ms: int
    end_ms: int
    flags: set = field(default_factory=set)
    quality: float = 0.0
    motion: float = 0.0
    scene_group: int = 0


@dataclass
class KeyframeRecord:
    shot_idx: int
    t_ms: int
    thumb_path: str  # relative to library root


_YEAR_RE = re.compile(r"^(?P<title>.*?)[\s._-]*[\(\[](?P<year>(18|19|20)\d\d)[\)\]].*$")


def parse_title_year(file_name: str) -> tuple[str, int | None]:
    """'She Done Him Wrong (1933).mp4' -> ('She Done Him Wrong', 1933); else cleaned stem, None."""
    stem = Path(file_name).stem
    m = _YEAR_RE.match(stem)
    year = None
    if m and m.group("title").strip():
        stem, year = m.group("title"), int(m.group("year"))
    title = re.sub(r"[._]+", " ", stem)
    title = re.sub(r"\s+", " ", title).strip(" -")
    return title or Path(file_name).stem, year


def flags_to_text(flags: Iterable[str]) -> str:
    return ",".join(sorted(set(flags)))


def text_to_flags(text: str) -> frozenset:
    return frozenset(f for f in (text or "").split(",") if f)


class Library:
    def __init__(self, root: Path, conn: sqlite3.Connection):
        self.root = root
        self.conn = conn

    # ---- lifecycle -------------------------------------------------------
    @classmethod
    def open(cls, library_dir: str | Path) -> "Library":
        root = Path(library_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "sources").mkdir(exist_ok=True)
        conn = sqlite3.connect(str(root / DB_NAME), timeout=30, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        lib = cls(root, conn)
        lib._migrate()
        return lib

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Library":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _tx(self):
        return _Transaction(self.conn)

    def schema_version(self) -> int:
        try:
            row = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        except sqlite3.OperationalError:
            return 0
        return int(row[0]) if row else 0

    def _migrate(self) -> None:
        with self._tx():
            current = self.schema_version()
            if current > SCHEMA_VERSION:
                raise RuntimeError(f"library schema {current} is newer than supported {SCHEMA_VERSION}")
            for version in range(current, SCHEMA_VERSION):
                for stmt in _split_sql(MIGRATIONS[version]):
                    self.conn.execute(stmt)
                self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                                  (str(version + 1),))

    # ---- paths -----------------------------------------------------------
    def source_dir(self, source_id: int) -> Path:
        return self.root / "sources" / str(source_id)

    def abspath(self, rel: str) -> Path:
        return self.root / rel

    # ---- sources ---------------------------------------------------------
    def get_or_create_source(self, path: str | Path, fingerprint: str, *, duration_ms: int, fps: str | None,
                             width: int, height: int) -> tuple[Source, bool]:
        """Return (source, created). An existing fingerprint with a new path updates the stored path."""
        path = str(Path(path).resolve())
        with self._tx():
            row = self.conn.execute("SELECT * FROM sources WHERE fingerprint=?", (fingerprint,)).fetchone()
            if row is not None:
                if row["path"] != path:
                    self.conn.execute("UPDATE sources SET path=? WHERE id=?", (path, row["id"]))
                return self.get_source(row["id"]), False
            title, year = parse_title_year(Path(path).name)
            cur = self.conn.execute(
                "INSERT INTO sources(path, fingerprint, title, year, duration_ms, fps, width, height, status,"
                " stages, created_at) VALUES (?,?,?,?,?,?,?,?, 'new', '{}', ?)",
                (path, fingerprint, title, year, duration_ms, fps, width, height, time.time()))
            return self.get_source(cur.lastrowid), True

    def get_source(self, source_id: int) -> Source:
        row = self.conn.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
        if row is None:
            raise KeyError(f"source {source_id} not found")
        return _source(row)

    def find_source(self, fingerprint: str) -> Source | None:
        row = self.conn.execute("SELECT * FROM sources WHERE fingerprint=?", (fingerprint,)).fetchone()
        return _source(row) if row else None

    def list_sources(self) -> list[Source]:
        return [_source(r) for r in self.conn.execute("SELECT * FROM sources ORDER BY id")]

    def delete_source(self, source_id: int) -> None:
        with self._tx():
            self.conn.execute("DELETE FROM sources WHERE id=?", (source_id,))
        shutil.rmtree(self.source_dir(source_id), ignore_errors=True)

    # ---- stages ----------------------------------------------------------
    def stage_version(self, source_id: int, stage: str) -> str | None:
        return self.get_source(source_id).stages.get(stage)

    def mark_stage_done(self, source_id: int, stage: str, version: str) -> None:
        with self._tx():
            stages = self._stages(source_id)
            stages[stage] = str(version)
            self.conn.execute("UPDATE sources SET stages=? WHERE id=?", (json.dumps(stages), source_id))

    def clear_stage(self, source_id: int, stage: str) -> None:
        with self._tx():
            stages = self._stages(source_id)
            stages.pop(stage, None)
            self.conn.execute("UPDATE sources SET stages=? WHERE id=?", (json.dumps(stages), source_id))

    def _stages(self, source_id: int) -> dict:
        row = self.conn.execute("SELECT stages FROM sources WHERE id=?", (source_id,)).fetchone()
        if row is None:
            raise KeyError(f"source {source_id} not found")
        return json.loads(row[0] or "{}")

    # ---- shots / keyframes ----------------------------------------------
    def replace_shots_and_keyframes(self, source_id: int, shots: list[ShotRecord], keyframes: list[KeyframeRecord],
                                    stage: str, version: str) -> None:
        """Atomically replace all shots/keyframes (and dependent faces) of a source and mark `stage` done.

        Dependent stages (embeddings, faces) are dropped from `stages` because keyframe ids change.
        """
        with self._tx():
            c = self.conn
            c.execute("DELETE FROM faces WHERE source_id=?", (source_id,))
            c.execute("DELETE FROM face_clusters WHERE source_id=?", (source_id,))
            c.execute("DELETE FROM keyframes WHERE source_id=?", (source_id,))
            c.execute("DELETE FROM shots WHERE source_id=?", (source_id,))
            ids: dict[int, int] = {}
            for s in shots:
                cur = c.execute(
                    "INSERT INTO shots(source_id, idx, start_ms, end_ms, flags, quality, motion, scene_group)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (source_id, s.idx, s.start_ms, s.end_ms, flags_to_text(s.flags), float(s.quality),
                     float(s.motion), int(s.scene_group)))
                ids[s.idx] = cur.lastrowid
            c.executemany(
                "INSERT INTO keyframes(shot_id, source_id, t_ms, thumb_path) VALUES (?,?,?,?)",
                [(ids[k.shot_idx], source_id, k.t_ms, k.thumb_path) for k in keyframes])
            stages = self._stages(source_id)
            for dep in DEPENDENT_STAGES:
                stages.pop(dep, None)
            stages[stage] = str(version)
            c.execute("UPDATE sources SET stages=?, status='indexed' WHERE id=?", (json.dumps(stages), source_id))

    def get_shots(self, source_id: int, usable_only: bool = False) -> list[Shot]:
        shots = [_shot(r) for r in self.conn.execute(
            "SELECT * FROM shots WHERE source_id=? ORDER BY idx", (source_id,))]
        return [s for s in shots if s.usable] if usable_only else shots

    def get_keyframes(self, source_id: int | None = None, shot_id: int | None = None) -> list[Keyframe]:
        if shot_id is not None:
            rows = self.conn.execute("SELECT * FROM keyframes WHERE shot_id=? ORDER BY t_ms", (shot_id,))
        elif source_id is not None:
            rows = self.conn.execute("SELECT * FROM keyframes WHERE source_id=? ORDER BY t_ms, id", (source_id,))
        else:
            rows = self.conn.execute("SELECT * FROM keyframes ORDER BY source_id, t_ms, id")
        return [_keyframe(r) for r in rows]

    def set_keyframe_emb_rows(self, rows: dict[int, int | None]) -> None:
        """Map keyframe_id -> row in sources/<id>/embeddings.npy (used by the embeddings stage)."""
        with self._tx():
            self.conn.executemany("UPDATE keyframes SET emb_row=? WHERE id=?", [(r, k) for k, r in rows.items()])

    # ---- faces / persons (filled by later stages) -------------------------
    def replace_faces(self, source_id: int, faces: list[dict], stage: str | None = None,
                      version: str | None = None) -> list[int]:
        """faces: dicts with keyframe_id, x, y, w, h, score, emb_row, optional cluster (int label per film).

        Cluster labels become face_clusters rows. Returns inserted face ids. Optionally marks `stage` done.
        """
        with self._tx():
            c = self.conn
            c.execute("DELETE FROM faces WHERE source_id=?", (source_id,))
            c.execute("DELETE FROM face_clusters WHERE source_id=?", (source_id,))
            cluster_ids: dict[int, int] = {}
            out = []
            for f in faces:
                label = f.get("cluster")
                cid = None
                if label is not None:
                    if label not in cluster_ids:
                        cluster_ids[label] = c.execute("INSERT INTO face_clusters(source_id) VALUES (?)",
                                                       (source_id,)).lastrowid
                    cid = cluster_ids[label]
                cur = c.execute(
                    "INSERT INTO faces(keyframe_id, source_id, x, y, w, h, score, emb_row, cluster_id)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (f["keyframe_id"], source_id, f["x"], f["y"], f["w"], f["h"], f.get("score", 0.0),
                     f.get("emb_row"), cid))
                out.append(cur.lastrowid)
            if stage:
                stages = self._stages(source_id)
                stages[stage] = str(version)
                c.execute("UPDATE sources SET stages=? WHERE id=?", (json.dumps(stages), source_id))
            return out

    def get_faces(self, source_id: int) -> list[Face]:
        return [Face(r["id"], r["keyframe_id"], r["source_id"], r["x"], r["y"], r["w"], r["h"], r["score"],
                     r["emb_row"], r["cluster_id"])
                for r in self.conn.execute("SELECT * FROM faces WHERE source_id=? ORDER BY id", (source_id,))]

    def get_or_create_person(self, name: str) -> int:
        with self._tx():
            row = self.conn.execute("SELECT id FROM persons WHERE name=?", (name,)).fetchone()
            if row:
                return row[0]
            return self.conn.execute("INSERT INTO persons(name) VALUES (?)", (name,)).lastrowid

    def assign_cluster_person(self, cluster_id: int, person_id: int | None) -> None:
        with self._tx():
            self.conn.execute("UPDATE face_clusters SET person_id=? WHERE id=?", (person_id, cluster_id))


class _Transaction:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.outer = False

    def __enter__(self):
        if self.conn.in_transaction:  # nested use: join the outer transaction
            self.outer = True
        else:
            self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        if self.outer:
            return False
        if exc_type is None:
            self.conn.execute("COMMIT")
        else:
            self.conn.execute("ROLLBACK")
        return False


def _split_sql(script: str) -> Iterator[str]:
    for stmt in script.split(";"):
        if stmt.strip():
            yield stmt


def _source(r: sqlite3.Row) -> Source:
    return Source(r["id"], r["path"], r["fingerprint"], r["title"], r["year"], r["duration_ms"], r["fps"],
                  r["width"] or 0, r["height"] or 0, r["status"], json.loads(r["stages"] or "{}"), r["created_at"])


def _shot(r: sqlite3.Row) -> Shot:
    return Shot(r["id"], r["source_id"], r["idx"], r["start_ms"], r["end_ms"], text_to_flags(r["flags"]),
                r["quality"], r["motion"], r["scene_group"])


def _keyframe(r: sqlite3.Row) -> Keyframe:
    return Keyframe(r["id"], r["shot_id"], r["source_id"], r["t_ms"], r["thumb_path"], r["emb_row"])
