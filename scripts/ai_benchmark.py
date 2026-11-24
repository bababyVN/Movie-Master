"""M3a spike: SigLIP 2 semantic search + YuNet/SFace face clustering on real films.

Usage:
    .venv\\Scripts\\python scripts\\ai_benchmark.py [--models base so400m] [--skip-search] [--skip-faces]

Frames are extracted with plain ffmpeg (384 px wide JPEG) into <out>/frames/<film>/; contact sheets go to
<out>/search/<model>/<query>.jpg and <out>/faces/. A JSON summary is written to <out>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"F:\AME_models\hf")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from movie_editor.ai.embedder import FAST_MODEL_ID, DEFAULT_MODEL_ID, SiglipEmbedder, save_embeddings, search  # noqa: E402
from movie_editor.ai.faces import (FaceAnalyzer, cluster_centroids, cluster_faces, crop_face,  # noqa: E402
                                   make_cluster_sheet)

FILMS = {
    "mae_west": (Path(r"C:\Users\Admin\Downloads\She Done Him Wrong (1933).mp4"), 3.0),
    "marilyn": (Path(r"C:\Users\Admin\Downloads\imdb-supercuts-marilyn-monroe-legends-of-the.mp4"), 1.0),
}
MODELS = {"base": FAST_MODEL_ID, "so400m": DEFAULT_MODEL_ID}
QUERIES = [
    "woman singing on a stage",
    "elegant woman in an evening gown",
    "close-up of a woman's face",
    "man sitting behind a desk",
    "crowd in a nightclub or saloon",
    "two people arguing",
    "couple kissing",
    "man in a police uniform",
    "people dancing",
    "a street at night",
    "horse-drawn carriage on a city street",
    "woman wearing a large feathered hat",
]


def extract_frames(out: Path) -> dict[str, list[tuple[Path, float]]]:
    frames = {}
    for film, (src, interval) in FILMS.items():
        d = out / "frames" / film
        if not any(d.glob("f_*.jpg")):
            d.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                            "-vf", f"fps=1/{interval:g},scale=384:-2", "-q:v", "3", str(d / "f_%05d.jpg")],
                           check=True)
        files = sorted(d.glob("f_*.jpg"))
        frames[film] = [(f, (int(f.stem[2:]) - 1) * interval) for f in files]
    return frames


def fmt_ts(sec: float) -> str:
    return f"{int(sec // 3600)}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"


def search_sheet(items: list[tuple[Path, str]], path: Path, title: str, cols: int = 4, tw: int = 256) -> None:
    tiles = []
    for f, label in items:
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (tw, int(img.shape[0] * tw / img.shape[1])))
        img = cv2.resize(img, (tw, 192)) if img.shape[0] != 192 else img
        cv2.rectangle(img, (0, 0), (tw, 20), (0, 0, 0), -1)
        cv2.putText(img, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    head = np.zeros((30, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(path))


def run_search(out: Path, frames: dict, model_keys: list[str], summary: dict) -> None:
    import torch

    flat = [(film, f, t) for film, lst in frames.items() for f, t in lst]
    paths = [f for _, f, _ in flat]
    for key in model_keys:
        emb = SiglipEmbedder(MODELS[key])
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        emb.embed_images(paths[:32])  # load + warm-up
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        x = emb.embed_images(paths, batch_size=32)
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        save_embeddings(out / "emb" / f"{key}.npy", x)
        t0 = time.perf_counter()
        q = emb.embed_texts(QUERIES)
        tq = time.perf_counter() - t0
        idx, sc = search(q, x, 12)
        res = {"model_version": emb.model_version, "device": emb.device, "dim": emb.dim, "images": len(paths),
               "img_per_s": round(len(paths) / dt, 1), "load_warmup_s": round(load_s, 1),
               "peak_vram_gb": round(vram, 2), "text_ms_per_query": round(1000 * tq / len(QUERIES), 1),
               "queries": {}}
        for qi, query in enumerate(QUERIES):
            items = [(flat[i][1], f"{flat[i][0][:4]} {fmt_ts(flat[i][2])} {s:.3f}") for i, s in zip(idx[qi], sc[qi])]
            slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")
            search_sheet(items, out / "search" / key / f"{slug}.jpg", f"[{key}] {query}")
            res["queries"][query] = {"top1": round(float(sc[qi][0]), 3), "top12": round(float(sc[qi][-1]), 3),
                                     "films": [flat[i][0][:4] for i in idx[qi]]}
        summary.setdefault("search", {})[key] = res
        print(f"{key}: {res['img_per_s']} img/s, peak VRAM {res['peak_vram_gb']} GB, dim {res['dim']}")
        del emb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_faces(out: Path, frames: dict, summary: dict, threshold: float, upscale_probe: bool) -> None:
    lst = [f for f, _ in frames["mae_west"]]
    if upscale_probe:  # how much does upscaling small keyframes help?
        probe = lst[::5]
        for up in (1.0, 1.5, 2.0):
            fa = FaceAnalyzer(upscale=up)
            t0 = time.perf_counter()
            n = sum(len(fa.analyze(f)) for f in probe)
            dt = time.perf_counter() - t0
            summary.setdefault("face_probe", {})[str(up)] = {"frames": len(probe), "faces": n,
                                                             "img_per_s": round(len(probe) / dt, 1)}
            print(f"upscale {up}: {n} faces on {len(probe)} frames, {len(probe) / dt:.1f} img/s")
    fa = FaceAnalyzer()
    t0 = time.perf_counter()
    dets, crops = [], []
    for f in lst:
        for d in fa.analyze(f):
            dets.append((f, d))
            crops.append(crop_face(f, d.bbox, size=80))
    dt = time.perf_counter() - t0
    embs = np.stack([d.embedding for _, d in dets])
    (out / "faces").mkdir(parents=True, exist_ok=True)
    np.save(out / "faces" / "mae_west_faces.npy", embs.astype(np.float16))
    res = {"model_version": fa.model_version, "frames": len(lst), "faces": len(dets),
           "img_per_s": round(len(lst) / dt, 1), "runs": {}}
    for thr, trim in [(0.363, 0.55), (threshold, None), (threshold, 0.55), (threshold, 0.60)]:
        labels = cluster_faces(embs, threshold=thr, min_cluster_size=3, min_centroid_sim=trim)
        tag = f"{thr:.3f}_trim{trim}"
        sizes = np.bincount(labels[labels >= 0]).tolist() if (labels >= 0).any() else []
        _, cents = cluster_centroids(embs, labels)
        cross = (cents @ cents.T)[np.triu_indices(len(cents), 1)] if len(cents) > 1 else np.zeros(0)
        res["runs"][tag] = {"clusters": len(sizes), "sizes_top10": sizes[:10],
                                 "noise": int((labels < 0).sum()),
                                 "max_centroid_cos": round(float(cross.max()), 3) if cross.size else None}
        make_cluster_sheet(crops, labels, out / "faces" / f"mae_west_t{tag}.jpg", embeddings=embs, show_outliers=5)
        print(f"{tag}: {len(sizes)} clusters, top sizes {sizes[:10]}, noise {(labels < 0).sum()}")
    summary["faces"] = res
    print(f"faces: {len(dets)} on {len(lst)} frames, {res['img_per_s']} img/s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(r"F:\AME_output\m3a"))
    ap.add_argument("--models", nargs="+", default=["base", "so400m"], choices=list(MODELS))
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--skip-faces", action="store_true")
    ap.add_argument("--face-threshold", type=float, default=0.40)
    ap.add_argument("--upscale-probe", action="store_true")
    args = ap.parse_args()
    frames = extract_frames(args.out)
    print({k: len(v) for k, v in frames.items()})
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if not args.skip_search:
        run_search(args.out, frames, args.models, summary)
    if not args.skip_faces:
        run_faces(args.out, frames, summary, args.face_threshold, args.upscale_probe)
    summary_path.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
