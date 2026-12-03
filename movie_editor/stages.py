"""Glue between the library (M2), local AI (M3a) and matching (M3b).

Per-source stages (cached in the library, versioned):
  shots       indexing.pipeline (shot boundaries + keyframe thumbnails)
  embeddings  SigLIP image embeddings of every keyframe -> sources/<id>/embeddings.npy
  faces       face detection + per-film clustering -> sources/<id>/faces.npy, faces table, clusters
  text        burned-in subtitle detection per keyframe -> sources/<id>/text.json
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .library import Library
from .match.assign import FootagePool, PoolShot
from .media import is_image

EMBEDDINGS_STAGE = "embeddings"
FACES_STAGE = "faces"
TEXT_STAGE = "text"
TEXT_VERSION = "subs-v1+phash-v1+blank-v2+green-v1"


def perceptual_hash(img: np.ndarray) -> int:
    """63-bit DCT hash; robust to small overlays/captions, unlike semantic embeddings."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeffs = cv2.dct(small)[:8, :8].flatten()[1:]
    bits = coeffs > np.median(coeffs)
    return int("".join("1" if b else "0" for b in bits), 2)


def _read(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def has_burned_subtitles(img: np.ndarray) -> bool:
    """Bright text with a dark outline in the lower band of the frame (typical burned-in subtitles)."""
    h, w = img.shape[:2]
    band = cv2.cvtColor(img[int(0.70 * h):int(0.96 * h), int(0.08 * w):int(0.92 * w)], cv2.COLOR_BGR2GRAY)
    bright = band > 200
    dark = cv2.dilate((band < 50).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    edges = (bright & dark).astype(np.uint8)
    if edges.sum() < 0.004 * edges.size:
        return False
    rows = edges.sum(axis=1)
    cols = (edges.sum(axis=0) > 0).mean()
    # Text forms one or two dense horizontal lines that span a good part of the width.
    return bool(cols > 0.12 and rows.max() > 0.04 * band.shape[1])


def is_greenscreen(img: np.ndarray) -> bool:
    """Detect saturated chroma-key green screen overlays inside a frame."""
    b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)
    chroma = (g > 130) & ((g - np.maximum(r, b)) > 55)
    if float(chroma.mean()) >= 0.03:
        return True
    h, w = img.shape[:2]
    center = chroma[int(0.15 * h):int(0.85 * h), int(0.15 * w):int(0.85 * w)]
    return center.size > 0 and float(center.mean()) >= 0.05


def is_blank(img: np.ndarray) -> bool:
    """Nearly featureless, near-all-black/white, dark-gray transition, or chroma-key frame."""
    if is_greenscreen(img):
        return True
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float((gray < 28).mean()) >= 0.94 and float(gray.std()) < 12.0:
        return True
    if float((gray < 20).mean()) >= 0.92 or float((gray > 240).mean()) >= 0.92:
        return True
    return float(gray.std()) < 9.0 and float(cv2.Laplacian(gray, cv2.CV_32F).var()) < 25.0


# Zero-shot "title card / on-screen text / watermarked / modern chyron" detection with SigLIP embeddings.
TITLE_CARD_PROBES = [
    "a title card with big letters",
    "text on a screen",
    "an intertitle with written words",
    "a caption with text over a picture",
    "a movie poster with a title",
    "a youtube subscribe end screen graphic with text",
    "a bright colored graphic slide with large text",
    "a dvd box advertisement with buy now text",
    "a stock archive video with a large center text watermark across the image",
    "a television news broadcast with a bright lower third text banner",
    "a modern youtuber talking directly to a webcam in a gaming or studio room",
]
SCENE_REFERENCES = ["a scene from a movie with people", "a black and white film still of actors",
                    "people talking in a room"]
TITLE_CARD_THRESHOLD = 0.035


def flag_title_cards(pool, embed_texts: Callable, threshold: float = TITLE_CARD_THRESHOLD) -> int:
    """Add the flag 'text' to shots where any keyframe looks like a title card / text overlay. Returns count."""
    if not len(pool.shots) or pool.embeddings.shape[0] == 0:
        return 0
    probes = np.asarray(embed_texts(TITLE_CARD_PROBES), np.float32)
    refs = np.asarray(embed_texts(SCENE_REFERENCES), np.float32)
    score = (pool.embeddings @ probes.T).max(1) - (pool.embeddings @ refs.T).max(1)
    count = 0
    for shot in pool.shots:
        if shot.kf_rows and float(score[shot.kf_rows].max()) > threshold:
            shot.flags = shot.flags | {"text"}
            count += 1
    return count


def run_ai_stages(lib: Library, source_ids: list[int], progress: Callable[[str], None] = print,
                  embedder=None, analyzer=None) -> None:
    for sid in source_ids:
        src = lib.get_source(sid)
        keyframes = lib.get_keyframes(sid)
        if not keyframes:
            continue
        paths = [lib.abspath(k.thumb_path) for k in keyframes]
        out_dir = lib.source_dir(sid)

        if embedder is not None and lib.stage_version(sid, EMBEDDINGS_STAGE) != embedder.model_version:
            from .ai.embedder import save_embeddings
            if not is_image(src.path):
                progress(f"embeddings: {src.title} ({len(paths)} keyframes)")
            embs = embedder.embed_images(paths)
            save_embeddings(out_dir / "embeddings.npy", embs)
            lib.set_keyframe_emb_rows({k.id: row for row, k in enumerate(keyframes)})
            lib.mark_stage_done(sid, EMBEDDINGS_STAGE, embedder.model_version)

        if lib.stage_version(sid, TEXT_STAGE) != TEXT_VERSION:
            flagged, blank, hashes = [], [], {}
            for k, p in zip(keyframes, paths):
                img = _read(p)
                if img is None:
                    continue
                hashes[str(k.id)] = perceptual_hash(img)
                if has_burned_subtitles(img):
                    flagged.append(k.id)
                if is_blank(img):
                    blank.append(k.id)
            (out_dir / "text.json").write_text(json.dumps({"subtitle_keyframes": flagged, "blank_keyframes": blank,
                                                           "phash": hashes}), encoding="utf-8")
            lib.mark_stage_done(sid, TEXT_STAGE, TEXT_VERSION)
            if len(flagged) > 0.2 * len(keyframes) and not is_image(src.path):
                progress(f"warning: {src.title}: {len(flagged)}/{len(keyframes)} keyframes seem to have burned-in "
                         "subtitles; a clean copy of this film would give better footage")

        if analyzer is not None:
            from .ai.faces import cluster_faces
            version = f"{analyzer.model_version}/cluster-default"
            if lib.stage_version(sid, FACES_STAGE) == version:
                continue
            if not is_image(src.path):
                progress(f"faces: {src.title}")
            rows, vectors = [], []
            for k, p in zip(keyframes, paths):
                for det in analyzer.analyze(p):
                    x, y, w, h = det.bbox
                    rows.append({"keyframe_id": k.id, "x": x, "y": y, "w": w, "h": h, "score": det.score,
                                 "emb_row": len(vectors)})
                    vectors.append(det.embedding)
            embs = np.array(vectors, dtype=np.float32).reshape(-1, 128)
            labels = cluster_faces(embs) if len(embs) else np.zeros(0, dtype=np.int64)
            for row, label in zip(rows, labels):
                row["cluster"] = int(label) if label >= 0 else None
            np.save(out_dir / "faces.npy", embs)
            lib.replace_faces(sid, rows, FACES_STAGE, version)
            label_to_db = {}
            for face in lib.get_faces(sid):
                if face.cluster_id is not None and face.emb_row is not None:
                    label_to_db[int(labels[face.emb_row])] = face.cluster_id
            (out_dir / "face_clusters.json").write_text(json.dumps({str(k): v for k, v in label_to_db.items()}),
                                                         encoding="utf-8")


# ---------------------------------------------------------------- sources metadata & photos
_INTENT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "that", "this", "official", "trailer", "movie",
    "film", "full", "video", "clip", "clips", "remastered", "restored", "version", "part", "1080p", "720p",
})


def source_sidecar(path: str | Path) -> dict:
    """Metadata written next to a downloaded source: '<file>.json' (persons, searched_for, target_beats, kind, licence)."""
    side = Path(str(path) + ".json")
    if not side.exists():
        return {}
    try:
        return json.loads(side.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


photo_sidecar = source_sidecar


def _infer_source_kind(path: str | Path, sidecar: dict) -> str:
    explicit = str(sidecar.get("kind") or "").lower().strip()
    if explicit in ("film", "trailer", "newsreel", "interview", "clip", "photo", "stock"):
        return explicit
    if is_image(path):
        return "photo"
    stem = Path(path).stem.lower()
    if "newsreel" in stem:
        return "newsreel"
    if any(tok in stem for tok in ("prelinger", "stock", "broll")):
        return "stock"
    if any(tok in stem for tok in ("interview", "screen test", "behind the scenes", "press conference")):
        return "interview"
    if "trailer" in stem:
        return "trailer"
    return "film"


def _tokenize_intent(*texts: str) -> frozenset[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", " ".join(texts).lower())
    return frozenset(t for t in tokens if t not in _INTENT_STOPWORDS and not t.isdigit())


def photo_persons(path: str | Path, known: set[str]) -> set[str]:
    """People on a photo, lower-case: from its sidecar, or a known name written in the file name."""
    found = {p.lower() for p in photo_sidecar(path).get("persons", []) if isinstance(p, str)}
    stem = " " + re.sub(r"[^a-z0-9]+", " ", Path(path).stem.lower()) + " "
    found |= {k for k in known if f" {re.sub(r'[^a-z0-9]+', ' ', k)} " in stem}
    return found


# ---------------------------------------------------------------- person naming workflow
def _film_label(src) -> str:
    return f"{src.title} ({src.year})" if src.year else src.title


def _safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", name)


def _cluster_info(lib: Library, sid: int) -> tuple[np.ndarray, list, dict[int, int]]:
    path = lib.source_dir(sid) / "face_clusters.json"
    label_to_db = {int(k): v for k, v in json.loads(path.read_text(encoding="utf-8")).items()} if path.exists() else {}
    faces_path = lib.source_dir(sid) / "faces.npy"
    embs = np.load(faces_path) if faces_path.exists() else np.zeros((0, 128), np.float32)
    return embs, lib.get_faces(sid), label_to_db


def person_names(lib: Library) -> dict[int, str]:
    """cluster db id -> person name"""
    rows = lib.conn.execute("SELECT fc.id, p.name FROM face_clusters fc JOIN persons p ON p.id = fc.person_id")
    return {r[0]: r[1] for r in rows}


def export_face_review(lib: Library, source_ids: list[int], review_dir: Path, min_size: int = 3) -> Path:
    from .ai.faces import cluster_centroids, crop_face, make_cluster_sheet, suggest_matches

    review_dir.mkdir(parents=True, exist_ok=True)
    names = person_names(lib)
    named_centroids: list[tuple[str, np.ndarray]] = []
    per_source = []
    known = {n.lower(): n for n in names.values()}
    for sid in source_ids:
        embs, faces, label_to_db = _cluster_info(lib, sid)
        src = lib.get_source(sid)
        if is_image(src.path):
            # A photo labelled with exactly one person and showing exactly one face is a reference picture
            # for suggestions. Photos are not listed for naming: they take their people from the sidecar.
            people = photo_persons(src.path, set(known))
            if len(people) == 1 and len(embs) == 1:
                person = next(iter(people))
                named_centroids.append((known.get(person, person.title()), embs[0] / np.linalg.norm(embs[0])))
            continue
        db_to_label = {v: k for k, v in label_to_db.items()}
        labels = np.full(len(embs), -1, dtype=np.int64)
        for f in faces:
            if f.emb_row is not None and f.cluster_id in db_to_label:
                labels[f.emb_row] = db_to_label[f.cluster_id]
        per_source.append((sid, embs, faces, labels, label_to_db))
        ids, cents = cluster_centroids(embs, labels) if len(embs) else (np.zeros(0, int), np.zeros((0, 128)))
        for label, cent in zip(ids, cents):
            name = names.get(label_to_db.get(int(label), -1))
            if name:
                named_centroids.append((name, cent))

    lines = ["# Write the person's name after '=' for clusters you recognise (same spelling as in your script).",
             "# Leave empty to ignore. Several clusters may get the same name. Then run: movie-editor faces --apply <this file>",
             ""]
    for sid, embs, faces, labels, label_to_db in per_source:
        src = lib.get_source(sid)
        film = _film_label(src)
        sheet = review_dir / f"{_safe(film)} [{sid}].jpg"
        keyframes = {k.id: k for k in lib.get_keyframes(sid)}
        crops = []
        for f in sorted(faces, key=lambda f: f.emb_row if f.emb_row is not None else -1):
            if f.emb_row is None:
                continue
            crops.append(crop_face(lib.abspath(keyframes[f.keyframe_id].thumb_path),
                                   (int(f.x), int(f.y), int(f.w), int(f.h))))
        if len(crops) == len(embs) and len(embs):
            make_cluster_sheet(crops, labels, sheet, embeddings=embs, show_outliers=2)
        lines.append(f"[{film}]  source={sid}  sheet={sheet.name}")
        ids, cents = cluster_centroids(embs, labels) if len(embs) else (np.zeros(0, int), np.zeros((0, 128)))
        for label, cent in zip(ids, cents):
            count = int((labels == label).sum())
            if count < min_size:
                continue
            current = names.get(label_to_db.get(int(label), -1), "")
            hint = ""
            if not current and named_centroids:
                sims = [(float(cent @ c), n) for n, c in named_centroids]
                best = max(sims)
                if best[0] >= 0.45 and suggest_matches(cent[None], np.array([c for n, c in named_centroids if n == best[1]])):
                    hint = f"   # looks like: {best[1]} ({best[0]:.2f})"
            lines.append(f"cluster {int(label)} ({count}) = {current}{hint}")
        lines.append("")
    path = review_dir / "persons.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def apply_person_names(lib: Library, path: Path) -> int:
    current_sid = None
    label_to_db: dict[int, int] = {}
    changed = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        header = re.match(r"\[.*\]\s+source=(\d+)", line)
        if header:
            current_sid = int(header.group(1))
            _, _, label_to_db = _cluster_info(lib, current_sid)
            continue
        m = re.match(r"cluster\s+(\d+)\s*(?:\(\d+\))?\s*=\s*(.*)$", line)
        if not m or current_sid is None:
            continue
        cluster_db = label_to_db.get(int(m.group(1)))
        if cluster_db is None:
            continue
        name = m.group(2).strip()
        lib.assign_cluster_person(cluster_db, lib.get_or_create_person(name) if name else None)
        changed += bool(name)
    return changed


# ---------------------------------------------------------------- footage pool
@dataclass
class PoolExtras:
    thumbs: dict[int, list[tuple[int, Path]]]  # shot_id -> [(t_ms, thumb path)]
    subtitle_shots: set[int]


def _estimate_shot_size(faces_in_shot: list, thumb_h: int) -> str:
    """Classify shot framing from detected face height relative to thumbnail height."""
    if not faces_in_shot:
        return "wide"
    max_frac = max(f.h / max(1, thumb_h) for f in faces_in_shot)
    if max_frac >= 0.30:
        return "close-up"
    if max_frac >= 0.14:
        return "medium"
    return "wide"


def build_pool(lib: Library, source_ids: list[int], folders: dict[int, str | None] | None = None,
               extra_known: set[str] | None = None) -> tuple[FootagePool, PoolExtras]:
    """extra_known: lower-case names (e.g. from the script plan) that may be written in photo file names."""
    from .ai.embedder import load_embeddings

    names = person_names(lib)
    known = {n.lower() for n in names.values()} | set(extra_known or ())
    shots: list[PoolShot] = []
    blocks: list[np.ndarray] = []
    offset = 0
    thumbs: dict[int, list[tuple[int, Path]]] = {}
    subtitle_shots: set[int] = set()
    for sid in source_ids:
        src = lib.get_source(sid)
        emb_path = lib.source_dir(sid) / "embeddings.npy"
        if not emb_path.exists():
            continue
        embs = np.asarray(load_embeddings(emb_path), dtype=np.float32)
        blocks.append(embs)
        text_path = lib.source_dir(sid) / "text.json"
        text_info = json.loads(text_path.read_text(encoding="utf-8")) if text_path.exists() else {}
        subtitle_kf = set(text_info.get("subtitle_keyframes", []))
        blank_kf = set(text_info.get("blank_keyframes", []))
        phashes = {int(k): v for k, v in text_info.get("phash", {}).items()}
        kf_by_shot: dict[int, list] = {}
        for k in lib.get_keyframes(sid):
            kf_by_shot.setdefault(k.shot_id, []).append(k)
        persons_by_kf: dict[int, set[str]] = {}
        faces_by_kf: dict[int, list] = {}
        for f in lib.get_faces(sid):
            faces_by_kf.setdefault(f.keyframe_id, []).append(f)
            name = names.get(f.cluster_id) if f.cluster_id is not None else None
            if name:
                persons_by_kf.setdefault(f.keyframe_id, set()).add(name.lower())
        extra_persons = frozenset(photo_persons(src.path, known)) if is_image(src.path) else frozenset()
        sidecar = source_sidecar(src.path)
        s_kind = _infer_source_kind(src.path, sidecar)
        intent_tags = _tokenize_intent(
            str(sidecar.get("searched_for") or ""),
            str(sidecar.get("event") or ""),
            str(sidecar.get("query") or ""),
            Path(src.path).stem,
        )
        target_beats = frozenset(
            int(b) for b in (sidecar.get("target_beats") or [])
            if isinstance(b, int) or (isinstance(b, str) and b.isdigit())
        )
        cast_hints = frozenset(
            p.lower().strip() for p in (sidecar.get("persons") or []) if isinstance(p, str) and p.strip()
        )
        if is_image(src.path):
            scale = min(1.0, 640 / max(1, src.width, src.height)) if max(src.width, src.height) > 0 else 1.0
            thumb_h = max(1, round(src.height * scale)) if src.height > 0 else 360
        else:
            tw = min(384, src.width) if src.width > 0 else 384
            thumb_h = max(1, round(tw * src.height / src.width)) if src.width > 0 and src.height > 0 else 288

        srt_cues = []
        srt_path = Path(src.path).with_suffix(".srt")
        if not is_image(src.path) and srt_path.is_file():
            try:
                from .srt import load_srt
                srt_cues = load_srt(srt_path).valid_cues
            except Exception:
                srt_cues = []
        cue_idx = 0

        for shot in lib.get_shots(sid):
            kfs = [k for k in kf_by_shot.get(shot.id, []) if k.emb_row is not None]
            persons = frozenset().union(*(persons_by_kf.get(k.id, set()) for k in kfs)) if kfs else frozenset()
            persons |= extra_persons
            shot_faces = [f for k in kfs for f in faces_by_kf.get(k.id, [])]
            flags = set(shot.flags)
            if kfs and sum(k.id in subtitle_kf for k in kfs) * 2 >= len(kfs):
                flags.add("subtitles")
                subtitle_shots.add(shot.id)
            if kfs and sum(k.id in blank_kf for k in kfs) * 2 >= len(kfs):
                flags.add("blank")
            sub_text = ""
            if srt_cues:
                while cue_idx < len(srt_cues) and srt_cues[cue_idx].end_ms <= shot.start_ms:
                    cue_idx += 1
                j = cue_idx
                parts = []
                while j < len(srt_cues) and srt_cues[j].start_ms < shot.end_ms:
                    if srt_cues[j].end_ms > shot.start_ms:
                        parts.append(srt_cues[j].text)
                    j += 1
                if parts:
                    sub_text = " ".join(parts)[:400]
            shots.append(PoolShot(shot.id, sid, src.path, _film_label(src), shot.start_ms, shot.end_ms,
                                  frozenset(flags), float(shot.quality), shot.scene_group, persons,
                                  any(k.id in faces_by_kf for k in kfs),
                                  [offset + k.emb_row for k in kfs], [k.t_ms for k in kfs],
                                  [phashes[k.id] for k in kfs if k.id in phashes],
                                  (folders or {}).get(sid),
                                  motion=float(shot.motion),
                                  shot_size=_estimate_shot_size(shot_faces, thumb_h),
                                  source_duration_ms=int(src.duration_ms),
                                  subtitle_text=sub_text,
                                  source_kind=s_kind,
                                  intent_tags=intent_tags,
                                  target_beats=target_beats,
                                  cast_hints=cast_hints))
            thumbs[shot.id] = [(k.t_ms, lib.abspath(k.thumb_path)) for k in kf_by_shot.get(shot.id, [])]
        offset += len(embs)
    matrix = np.vstack(blocks) if blocks else np.zeros((0, 1), np.float32)
    return FootagePool(shots, matrix), PoolExtras(thumbs, subtitle_shots)


def thumb_resolver(extras: PoolExtras, fps) -> Callable:
    def resolve(clip) -> Path | None:
        options = extras.thumbs.get(clip.shot_id or -1)
        if not options or clip.source_start_ms is None:
            return None
        mid = clip.source_start_ms + int(clip.frames * 1000 / fps / 2)
        return min(options, key=lambda o: abs(o[0] - mid))[1]
    return resolve
