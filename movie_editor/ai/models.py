"""Model locations and download helpers for the local AI models.

HF models are cached under ``HF_HOME`` (defaults to ``F:\\AME_models\\hf`` when unset, so large downloads
do not land on the small C: drive). ONNX models (OpenCV Zoo, Apache-2.0) live in ``<repo>/models/``.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HF_HOME = r"F:\AME_models\hf"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = REPO_ROOT / "models"

_ZOO_MEDIA = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
_ZOO_RAW = "https://github.com/opencv/opencv_zoo/raw/main/models"


@dataclass(frozen=True)
class OnnxModel:
    filename: str
    subdir: str
    min_bytes: int  # anything smaller is an LFS pointer / HTML error page

    @property
    def urls(self) -> list[str]:
        return [f"{base}/{self.subdir}/{self.filename}" for base in (_ZOO_MEDIA, _ZOO_RAW)]


YUNET = OnnxModel("face_detection_yunet_2023mar.onnx", "face_detection_yunet", 100_000)
SFACE = OnnxModel("face_recognition_sface_2021dec.onnx", "face_recognition_sface", 10_000_000)


def ensure_hf_home() -> str:
    """Point HF_HOME at drive F unless the user already set it. Must run before importing transformers."""
    return os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)


def models_dir() -> Path:
    return Path(os.environ.get("AME_MODELS_DIR", DEFAULT_MODELS_DIR))


def model_path(model: OnnxModel, directory: Path | None = None) -> Path:
    return (directory or models_dir()) / model.filename


def is_valid_model_file(path: Path, model: OnnxModel) -> bool:
    if not path.is_file() or path.stat().st_size < model.min_bytes:
        return False
    with open(path, "rb") as fh:
        head = fh.read(64)
    return not head.startswith(b"version https://git-lfs") and not head.lstrip().startswith(b"<")


def download_model(model: OnnxModel, directory: Path | None = None, timeout: float = 60.0) -> Path:
    """Download an OpenCV Zoo ONNX model if missing; verifies it is a real file, not an LFS pointer."""
    dest = model_path(model, directory)
    if is_valid_model_file(dest, model):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    errors: list[str] = []
    for url in model.urls:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if is_valid_model_file(tmp, model):
                tmp.replace(dest)
                return dest
            errors.append(f"{url}: implausible file ({tmp.stat().st_size} bytes)")
        except OSError as exc:
            errors.append(f"{url}: {exc}")
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {model.filename}: " + "; ".join(errors))


def download_face_models(directory: Path | None = None) -> tuple[Path, Path]:
    return download_model(YUNET, directory), download_model(SFACE, directory)
