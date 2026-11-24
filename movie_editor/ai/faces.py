"""Face detection (YuNet), recognition embeddings (SFace) and per-film clustering.

Both models are OpenCV Zoo ONNX files (Apache-2.0) run through ``cv2.FaceDetectorYN`` / ``cv2.FaceRecognizerSF``
on the CPU. Identity is never inferred automatically: clusters are shown to the user on contact sheets and named
by hand; :func:`suggest_matches` only proposes cross-film links for the user to confirm.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from movie_editor.ai.models import SFACE, YUNET, download_model, model_path

FACES_VERSION = "1"  # bump when detection/alignment parameters change (cache invalidation)
SFACE_COSINE_THRESHOLD = 0.363  # OpenCV's recommended same-person threshold for SFace
# Tuned on "She Done Him Wrong" (1933) keyframes: stricter than SFace's 1:1 threshold because average
# linkage over many low-res B&W faces otherwise chains different people together. Members far from their
# cluster centroid are trimmed to noise (DEFAULT_MIN_CENTROID_SIM), which removed most strangers in cluster tails.
DEFAULT_CLUSTER_THRESHOLD = 0.40
DEFAULT_MIN_CENTROID_SIM = 0.60

ImageInput = Path | str | np.ndarray


@dataclass
class FaceDetection:
    bbox: tuple[int, int, int, int]  # x, y, w, h in the input image's pixel coordinates
    score: float
    embedding: np.ndarray  # (128,) float32, L2-normalised
    landmarks: np.ndarray | None = field(default=None, repr=False)  # (5, 2): eyes, nose, mouth corners


def _read_bgr(image: ImageInput) -> np.ndarray:
    if isinstance(image, np.ndarray):
        img = image
    else:
        data = np.fromfile(str(image), dtype=np.uint8)  # works with non-ASCII Windows paths
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot decode image {image}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


class FaceAnalyzer:
    """Detect faces and compute SFace embeddings.

    numpy inputs are expected in OpenCV BGR order (grayscale is accepted). Small keyframes are upscaled by
    ``upscale`` before detection (YuNet misses faces below ~20 px); bboxes are returned in input coordinates.
    """

    def __init__(self, models_dir: Path | None = None, score_threshold: float = 0.8, nms_threshold: float = 0.3,
                 min_face_size: int = 24, upscale: float = 1.5, max_side: int = 1280, top_k: int = 50,
                 download: bool = True):
        det_path, rec_path = model_path(YUNET, models_dir), model_path(SFACE, models_dir)
        if download:
            det_path, rec_path = download_model(YUNET, models_dir), download_model(SFACE, models_dir)
        if not det_path.is_file() or not rec_path.is_file():
            raise FileNotFoundError(f"face models missing in {det_path.parent}")
        self.score_threshold = score_threshold
        self.min_face_size = min_face_size
        self.upscale = upscale
        self.max_side = max_side
        self._detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), score_threshold,
                                                   nms_threshold, top_k)
        self._recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

    @property
    def model_version(self) -> str:
        return (f"yunet2023mar+sface2021dec/faces-v{FACES_VERSION}"
                f"/s{self.score_threshold}/m{self.min_face_size}/u{self.upscale}")

    def _scale_for(self, img: np.ndarray) -> float:
        h, w = img.shape[:2]
        scale = max(1.0, self.upscale)
        return min(scale, self.max_side / max(h, w)) if max(h, w) * scale > self.max_side else scale

    def detect_raw(self, image: ImageInput) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (working image, YuNet rows (N, 15) in working coords, scale factor)."""
        img = _read_bgr(image)
        scale = self._scale_for(img)
        work = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        h, w = work.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(work)
        if faces is None:
            faces = np.zeros((0, 15), dtype=np.float32)
        return work, faces, scale

    def analyze(self, image: ImageInput) -> list[FaceDetection]:
        work, faces, scale = self.detect_raw(image)
        results: list[FaceDetection] = []
        for row in faces:
            score = float(row[14])
            if score < self.score_threshold:
                continue
            x, y, w, h = (row[:4] / scale).tolist()
            if min(w, h) < self.min_face_size:
                continue
            aligned = self._recognizer.alignCrop(work, row)
            emb = self._recognizer.feature(aligned).reshape(-1).astype(np.float32)
            emb /= max(float(np.linalg.norm(emb)), 1e-12)
            results.append(FaceDetection(
                bbox=(int(round(x)), int(round(y)), int(round(w)), int(round(h))),
                score=score,
                embedding=emb,
                landmarks=(row[4:14].reshape(5, 2) / scale).astype(np.float32),
            ))
        return results


# -- clustering ----------------------------------------------------------------------------------------

def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cluster_faces(embeddings: np.ndarray, threshold: float = DEFAULT_CLUSTER_THRESHOLD,
                  min_cluster_size: int = 3, method: str = "average",
                  min_centroid_sim: float | None = DEFAULT_MIN_CENTROID_SIM) -> np.ndarray:
    """Agglomerative clustering on cosine similarity (scipy).

    Clusters merge while their linkage similarity is >= ``threshold``. ``method`` is a scipy linkage method:
    "average" (default) balances purity and recall, "complete" is the most conservative, "single" equals
    connected components of the >= threshold graph (prone to chaining). Clusters smaller than
    ``min_cluster_size`` become noise (-1). Members whose cosine to their cluster centroid is below
    ``min_centroid_sim`` are also sent to noise (trims chained-in strangers; ``None`` disables).
    Labels are renumbered 0..K-1 by descending cluster size.
    Memory is O(N^2) (condensed distance matrix): fine for a few 10k faces per film.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    emb = np.asarray(embeddings)
    n = emb.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n == 1:
        raw = np.zeros(1, dtype=np.int64)
    else:
        dist = pdist(_normalize(emb), metric="cosine")
        np.clip(dist, 0.0, 2.0, out=dist)
        z = linkage(dist, method=method)
        raw = fcluster(z, t=1.0 - threshold, criterion="distance").astype(np.int64)
    if min_centroid_sim is not None and n > 1:
        emb_n = _normalize(emb)
        for cid in np.unique(raw):
            members = np.nonzero(raw == cid)[0]
            if members.size < 2:
                continue
            cent = emb_n[members].mean(axis=0)
            cent /= max(np.linalg.norm(cent), 1e-12)
            raw[members[emb_n[members] @ cent < min_centroid_sim]] = -1
    raw_valid = raw >= 0
    ids, counts = np.unique(raw[raw_valid], return_counts=True)
    order = sorted(zip(ids, counts), key=lambda t: (-t[1], t[0]))
    labels = np.full(n, -1, dtype=np.int64)
    next_label = 0
    for cid, count in order:
        if count < min_cluster_size:
            continue
        labels[raw == cid] = next_label
        next_label += 1
    return labels


def cluster_centroids(embeddings: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (cluster ids, L2-normalised mean embedding per cluster), ignoring noise (-1)."""
    labels = np.asarray(labels)
    ids = np.array(sorted(int(c) for c in set(labels.tolist()) if c >= 0), dtype=np.int64)
    if ids.size == 0:
        return ids, np.zeros((0, np.asarray(embeddings).shape[1]), dtype=np.float32)
    emb = _normalize(embeddings)
    cents = np.stack([emb[labels == c].mean(axis=0) for c in ids])
    return ids, _normalize(cents).astype(np.float32)


def suggest_matches(cluster_centroids_a: np.ndarray, cluster_centroids_b: np.ndarray,
                    threshold: float = SFACE_COSINE_THRESHOLD, mutual_best: bool = True
                    ) -> list[tuple[int, int, float]]:
    """Suggest (row_a, row_b, cosine) cluster pairs across two films, highest similarity first.

    With ``mutual_best`` only pairs that are each other's best match are returned. Suggestions only; the
    user confirms identities.
    """
    a, b = np.asarray(cluster_centroids_a), np.asarray(cluster_centroids_b)
    if a.size == 0 or b.size == 0:
        return []
    sim = _normalize(a) @ _normalize(b).T
    best_b = sim.argmax(axis=1)
    best_a = sim.argmax(axis=0)
    out = []
    for i, j in zip(*np.nonzero(sim >= threshold)):
        if mutual_best and (best_b[i] != j or best_a[j] != i):
            continue
        out.append((int(i), int(j), float(sim[i, j])))
    out.sort(key=lambda t: -t[2])
    return out


# -- contact sheets ------------------------------------------------------------------------------------

def crop_face(image: ImageInput, bbox: tuple[int, int, int, int], margin: float = 0.25,
              size: int = 96) -> np.ndarray:
    """Square BGR crop around a bbox with relative margin, resized to ``size`` px."""
    img = _read_bgr(image)
    x, y, w, h = bbox
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = img[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC)


def make_cluster_sheet(crops: Sequence[np.ndarray], labels: np.ndarray, out_path: Path | str,
                       embeddings: np.ndarray | None = None, per_cluster: int = 12, thumb: int = 80,
                       clusters_per_sheet: int = 20, include_noise: bool = False,
                       show_outliers: int = 0) -> list[Path]:
    """Write contact sheet JPEG(s): one row of face crops per cluster, labelled "cluster N (count)".

    If ``embeddings`` are given, each row shows the faces closest to the cluster centroid first; the last
    ``show_outliers`` slots then show the cluster's least typical members (red frame) so impurities are visible.
    More than ``clusters_per_sheet`` clusters are split into ``<stem>_p2.jpg``, ``_p3`` ... Returns written paths.
    """
    labels = np.asarray(labels)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(c) for c in labels.tolist() if c >= 0})
    ids.sort(key=lambda c: (-(labels == c).sum(), c))
    if include_noise and (labels < 0).any():
        ids.append(-1)
    label_w = 150
    pages = [ids[i:i + clusters_per_sheet] for i in range(0, len(ids), clusters_per_sheet)] or [[]]
    written = []
    for p, page in enumerate(pages):
        sheet = np.full((max(1, len(page)) * (thumb + 4) + 4, label_w + per_cluster * (thumb + 4) + 4, 3),
                        32, dtype=np.uint8)
        for r, cid in enumerate(page):
            members = np.nonzero(labels == cid)[0]
            if embeddings is not None and cid >= 0 and members.size:
                emb = _normalize(np.asarray(embeddings)[members])
                cent = emb.mean(axis=0)
                members = members[np.argsort(-(emb @ cent))]
            n_out = min(show_outliers, max(0, members.size - per_cluster)) if cid >= 0 else 0
            shown = list(members[:per_cluster - n_out]) + (list(members[-n_out:]) if n_out else [])
            y = 4 + r * (thumb + 4)
            name = "noise" if cid < 0 else f"cluster {cid}"
            cv2.putText(sheet, name, (6, y + thumb // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.putText(sheet, f"({members.size})", (6, y + thumb // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (200, 200, 200), 1, cv2.LINE_AA)
            for c, idx in enumerate(shown):
                crop = crops[int(idx)]
                if crop.ndim == 2:
                    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
                if crop.shape[:2] != (thumb, thumb):
                    crop = cv2.resize(crop, (thumb, thumb), interpolation=cv2.INTER_AREA)
                x = label_w + 4 + c * (thumb + 4)
                sheet[y:y + thumb, x:x + thumb] = crop
                if c >= len(shown) - n_out:  # least typical members, framed red
                    cv2.rectangle(sheet, (x, y), (x + thumb - 1, y + thumb - 1), (0, 0, 255), 2)
        path = out_path if p == 0 else out_path.with_name(f"{out_path.stem}_p{p + 1}{out_path.suffix}")
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        buf.tofile(str(path))
        written.append(path)
    return written
