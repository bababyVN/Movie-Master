"""Image-text embeddings (SigLIP 2) for semantic footage search.

Images and texts are embedded into one space; search is a plain NumPy matmul over L2-normalised vectors.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

from movie_editor.ai.models import ensure_hf_home

# Default chosen in the M3a spike (see scripts/ai_benchmark.py and the M3a report): so400m-384 is clearly
# better on old B&W footage and still fast enough (~100+ img/s fp16 on an RTX 3070, ~2.5 GB VRAM).
DEFAULT_MODEL_ID = "google/siglip2-so400m-patch14-384"
FAST_MODEL_ID = "google/siglip2-base-patch16-224"
EMBEDDER_VERSION = "1"  # bump when preprocessing / prompt handling changes
TEXT_MAX_LENGTH = 64  # SigLIP 2 model card: padding="max_length", max_length=64
PROMPT_TEMPLATE = "a photo of {}."
_PROMPT_PREFIXES = ("a photo", "a picture", "an image", "a still", "a film still", "a photograph", "a close-up photo")

ImageInput = Path | str | np.ndarray


@runtime_checkable
class ImageTextEmbedder(Protocol):
    model_id: str
    dim: int

    @property
    def model_version(self) -> str: ...

    def embed_images(self, images: Sequence[ImageInput], batch_size: int = 32) -> np.ndarray: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def format_prompt(query: str, template: str = PROMPT_TEMPLATE) -> str:
    """Turn a visual query into a short SigLIP-style caption ("a photo of ...")."""
    q = " ".join(query.strip().split()).rstrip(".")
    if not q:
        raise ValueError("empty query")
    low = q.lower()
    if low.startswith(_PROMPT_PREFIXES):
        return low + "."
    return template.format(low)


def to_rgb_array(image: ImageInput) -> np.ndarray:
    """Load/convert to an HxWx3 uint8 RGB array (grayscale, RGBA and palette images are converted).

    NumPy inputs are assumed to be RGB (or single-channel gray); convert OpenCV BGR arrays before calling.
    """
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"unsupported image array shape {image.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    with Image.open(image) as im:
        return np.asarray(im.convert("RGB"))


def search(query_emb: np.ndarray, image_embs: np.ndarray, top_k: int,
           chunk_rows: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Cosine top-k over L2-normalised embeddings.

    ``query_emb`` of shape (dim,) returns (indices (k,), scores (k,)); shape (Q, dim) returns (Q, k) arrays.
    Results are sorted by descending score. ``image_embs`` may be a float16 memmap; it is scored in chunks.
    """
    q = np.asarray(query_emb, dtype=np.float32)
    single = q.ndim == 1
    q2 = q[None, :] if single else q
    n = image_embs.shape[0]
    k = max(0, min(int(top_k), n))
    if k == 0 or n == 0:
        empty_i = np.zeros((q2.shape[0], 0), dtype=np.int64)
        empty_s = np.zeros((q2.shape[0], 0), dtype=np.float32)
        return (empty_i[0], empty_s[0]) if single else (empty_i, empty_s)
    scores = np.empty((q2.shape[0], n), dtype=np.float32)
    for start in range(0, n, chunk_rows):
        block = np.asarray(image_embs[start:start + chunk_rows], dtype=np.float32)
        scores[:, start:start + block.shape[0]] = q2 @ block.T
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1).astype(np.int64)
    sc = np.take_along_axis(part_scores, order, axis=1)
    return (idx[0], sc[0]) if single else (idx, sc)


def save_embeddings(path: Path | str, embs: np.ndarray) -> Path:
    """Store embeddings as float16 ``.npy`` (atomic replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, np.asarray(embs, dtype=np.float16))
    tmp.replace(path)
    return path


def load_embeddings(path: Path | str, mmap: bool = True) -> np.ndarray:
    """Load a float16 embedding matrix; memory-mapped (read-only) by default."""
    return np.load(Path(path), mmap_mode="r" if mmap else None)


class SiglipEmbedder:
    """HF SigLIP 2 embedder: fp16 on CUDA, fp32 on CPU, model loaded lazily on first use."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "auto", num_workers: int = 8,
                 prompt_template: str | None = PROMPT_TEMPLATE):
        self.model_id = model_id
        self.device_pref = device
        self.num_workers = num_workers
        self.prompt_template = prompt_template
        self._model = None
        self._processor = None
        self._device = None
        self._dtype = None
        self._dim: int | None = None
        self._revision = "unknown"
        self._lock = threading.Lock()

    # -- loading -------------------------------------------------------------------------------------
    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            ensure_hf_home()
            import torch
            from transformers import AutoModel, AutoProcessor

            if self.device_pref == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device_pref
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            model = AutoModel.from_pretrained(self.model_id, dtype=dtype)
            model.eval().to(device)
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._device, self._dtype = device, dtype
            cfg = model.config
            self._dim = int(getattr(cfg, "projection_dim", None) or cfg.vision_config.hidden_size)
            self._revision = _snapshot_revision(self.model_id) or str(getattr(cfg, "_commit_hash", None) or "unknown")[:12]
            ip = self._processor.image_processor
            size = ip.size
            if isinstance(size, dict):
                h = size.get("height") or size.get("shortest_edge")
                w = size.get("width") or size.get("shortest_edge")
            else:
                h = getattr(size, "height", None) or size["height"]
                w = getattr(size, "width", None) or size["width"]
            self._size = (int(w), int(h))
            self._mean = np.asarray(ip.image_mean, dtype=np.float32)
            self._std = np.asarray(ip.image_std, dtype=np.float32)
            self._rescale = float(getattr(ip, "rescale_factor", 1 / 255))
            resample = getattr(ip, "resample", Image.Resampling.BILINEAR)
            self._resample = Image.Resampling(int(resample)) if resample is not None else Image.Resampling.BILINEAR
            self._model = model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._load()
        return int(self._dim)  # type: ignore[arg-type]

    @property
    def device(self) -> str:
        if self._device is None:
            self._load()
        return str(self._device)

    @property
    def model_version(self) -> str:
        """Cache key for stored embeddings (model + weights revision + preprocessing version)."""
        if self._model is None:
            self._load()
        return f"{self.model_id}@{self._revision}/emb-v{EMBEDDER_VERSION}"

    # -- images --------------------------------------------------------------------------------------
    def _preprocess(self, image: ImageInput) -> np.ndarray:
        arr = to_rgb_array(image)
        im = Image.fromarray(arr)
        if im.size != self._size:
            im = im.resize(self._size, self._resample)
        x = np.asarray(im, dtype=np.float32) * self._rescale
        x = (x - self._mean) / self._std
        return x.transpose(2, 0, 1)

    def _batches(self, images: Sequence[ImageInput], batch_size: int) -> Iterator[np.ndarray]:
        """Yield preprocessed batches; the next batch is decoded in worker threads while the GPU runs."""
        chunks = [images[i:i + batch_size] for i in range(0, len(images), batch_size)]
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            def submit(chunk):
                return [pool.submit(self._preprocess, im) for im in chunk]
            pending = [submit(c) for c in chunks[:2]]
            nxt = 2
            while pending:
                futs = pending.pop(0)
                if nxt < len(chunks):
                    pending.append(submit(chunks[nxt]))
                    nxt += 1
                yield np.stack([f.result() for f in futs])

    def embed_images(self, images: Sequence[ImageInput], batch_size: int = 32) -> np.ndarray:
        self._load()
        import torch

        if len(images) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        with torch.inference_mode():
            for batch in self._batches(list(images), batch_size):
                pix = torch.from_numpy(batch).to(self._device, dtype=self._dtype, non_blocking=True)
                feats = _features(self._model.get_image_features(pixel_values=pix))
                out.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(out))

    # -- texts ---------------------------------------------------------------------------------------
    def embed_texts(self, texts: Sequence[str], use_template: bool = True) -> np.ndarray:
        self._load()
        import torch

        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        prompts = [format_prompt(t, self.prompt_template) if (use_template and self.prompt_template) else t
                   for t in texts]
        enc = self._processor(text=prompts, padding="max_length", max_length=TEXT_MAX_LENGTH,
                              truncation=True, return_tensors="pt")
        enc = {k: v.to(self._device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            feats = _features(self._model.get_text_features(input_ids=enc["input_ids"]))
        return l2_normalize(feats.float().cpu().numpy())


def _snapshot_revision(model_id: str) -> str | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(model_id, "config.json")
        return Path(cfg).parent.name[:12] if isinstance(cfg, str) else None
    except Exception:  # local dir / not in cache
        return None


def _features(output):
    """transformers 5 may return a ModelOutput instead of a tensor from get_*_features."""
    if hasattr(output, "pooler_output") and not hasattr(output, "shape"):
        return output.pooler_output
    return output
