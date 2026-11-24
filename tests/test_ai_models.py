"""Tests that need the real models (SigLIP 2 in the HF cache, YuNet/SFace ONNX in models/).

Marked ``ai``; skipped automatically when the model files are not present. Run only these with
``pytest -m ai``.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from movie_editor.ai.models import SFACE, YUNET, ensure_hf_home, is_valid_model_file, model_path

ensure_hf_home()

FAST_MODEL = "google/siglip2-base-patch16-224"
FACE_IMAGE = Path(os.environ.get("AME_TEST_FACE_IMAGE", r"F:\AME_output\m3a\frames\mae_west\f_00479.jpg"))


def _hf_cached(model_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return all(isinstance(try_to_load_from_cache(model_id, f), str)
                   for f in ("config.json", "model.safetensors"))
    except Exception:
        return False


face_models = pytest.mark.skipif(
    not (is_valid_model_file(model_path(YUNET), YUNET) and is_valid_model_file(model_path(SFACE), SFACE)),
    reason="YuNet/SFace ONNX models not downloaded (movie_editor.ai.models.download_face_models)")
siglip_model = pytest.mark.skipif(not _hf_cached(FAST_MODEL), reason=f"{FAST_MODEL} not in HF cache")
pytestmark = pytest.mark.ai


@pytest.fixture(scope="module")
def embedder():
    from movie_editor.ai.embedder import SiglipEmbedder

    return SiglipEmbedder(FAST_MODEL)


def _solid(rgb, size=(96, 128)):
    return np.full((*size, 3), rgb, np.uint8)


@siglip_model
def test_siglip_text_image_alignment(embedder):
    images = [_solid((220, 20, 20)), _solid((20, 40, 220)), np.full((96, 128), 255, np.uint8)]  # last: grayscale
    x = embedder.embed_images(images, batch_size=2)
    t = embedder.embed_texts(["a plain red image", "a plain blue image", "a plain white image"])
    assert x.shape == (3, embedder.dim) and t.shape == (3, embedder.dim)
    assert x.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, rtol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1.0, rtol=1e-4)
    assert (t @ x.T).argmax(axis=1).tolist() == [0, 1, 2]
    assert embedder.model_version.startswith(FAST_MODEL + "@")


@siglip_model
def test_siglip_paths_equal_arrays(embedder, tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), img[:, :, ::-1])
    a, b = embedder.embed_images([p, img])
    assert float(a @ b) > 0.999
    assert embedder.embed_images([]).shape == (0, embedder.dim)


@face_models
def test_face_analyzer_blank_image_has_no_faces():
    from movie_editor.ai.faces import FaceAnalyzer

    fa = FaceAnalyzer(download=False)
    assert fa.analyze(np.zeros((288, 384, 3), np.uint8)) == []
    assert fa.analyze(np.full((288, 384), 128, np.uint8)) == []


@face_models
@pytest.mark.skipif(not FACE_IMAGE.is_file(), reason="real face test frame not available (AME_TEST_FACE_IMAGE)")
def test_face_analyzer_real_frame_flip_consistency():
    from movie_editor.ai.faces import SFACE_COSINE_THRESHOLD, FaceAnalyzer

    fa = FaceAnalyzer(download=False)
    img = cv2.imdecode(np.fromfile(str(FACE_IMAGE), np.uint8), cv2.IMREAD_COLOR)
    faces = fa.analyze(img)
    assert faces, "expected at least one face"
    f = max(faces, key=lambda d: d.bbox[2] * d.bbox[3])
    x, y, w, h = f.bbox
    assert 0 <= x < img.shape[1] and 0 <= y < img.shape[0] and w >= fa.min_face_size
    assert f.embedding.shape == (128,)
    assert abs(float(np.linalg.norm(f.embedding)) - 1.0) < 1e-4
    flipped = max(fa.analyze(img[:, ::-1].copy()), key=lambda d: d.bbox[2] * d.bbox[3])
    assert float(f.embedding @ flipped.embedding) > SFACE_COSINE_THRESHOLD
