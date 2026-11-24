"""Unit tests for movie_editor.ai (no model downloads needed)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from movie_editor.ai.embedder import (ImageTextEmbedder, SiglipEmbedder, format_prompt, l2_normalize,
                                      load_embeddings, save_embeddings, search, to_rgb_array)
from movie_editor.ai.faces import (cluster_centroids, cluster_faces, crop_face, make_cluster_sheet,
                                   suggest_matches)
from movie_editor.ai.models import SFACE, YUNET, is_valid_model_file


def _unit(rng, n, d):
    return l2_normalize(rng.normal(size=(n, d)))


# -- embedder helpers ------------------------------------------------------------------------------------

def test_l2_normalize_rows_unit_and_zero_safe():
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    y = l2_normalize(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y[0], [0.6, 0.8], rtol=1e-6)
    assert np.all(np.isfinite(y[1]))


def test_search_ranks_by_cosine():
    rng = np.random.default_rng(0)
    embs = _unit(rng, 100, 16)
    q = embs[42] + 0.01 * rng.normal(size=16)
    idx, sc = search(l2_normalize(q), embs, 5)
    assert idx[0] == 42
    assert idx.shape == (5,) and sc.shape == (5,)
    assert np.all(np.diff(sc) <= 1e-7)
    np.testing.assert_allclose(sc, (embs @ l2_normalize(q))[idx], rtol=1e-5)


@settings(max_examples=30, deadline=None)
@given(n=st.integers(1, 60), k=st.integers(0, 80), q=st.integers(1, 3), seed=st.integers(0, 1000))
def test_search_matches_full_sort(n, k, q, seed):
    rng = np.random.default_rng(seed)
    embs = _unit(rng, n, 8).astype(np.float16)
    queries = _unit(rng, q, 8)
    idx, sc = search(queries, embs, k, chunk_rows=7)
    kk = min(k, n)
    assert idx.shape == (q, kk) and sc.shape == (q, kk)
    full = queries @ embs.astype(np.float32).T
    for i in range(q):
        np.testing.assert_allclose(sc[i], np.sort(full[i])[::-1][:kk], rtol=1e-5, atol=1e-6)


def test_search_empty_library():
    idx, sc = search(np.ones(4, np.float32) / 2, np.zeros((0, 4), np.float16), 10)
    assert idx.shape == (0,) and sc.shape == (0,)


def test_embedding_store_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    embs = _unit(rng, 50, 32)
    path = save_embeddings(tmp_path / "src" / "embeddings.npy", embs)
    loaded = load_embeddings(path)
    assert loaded.dtype == np.float16 and loaded.shape == (50, 32)
    assert isinstance(loaded, np.memmap)
    np.testing.assert_allclose(loaded.astype(np.float32), embs, atol=1e-3)
    assert not list(tmp_path.glob("**/*.tmp.npy"))
    idx, _ = search(embs[7], loaded, 1)
    assert idx[0] == 7


@pytest.mark.parametrize("query,expected", [
    ("woman singing on a stage", "a photo of woman singing on a stage."),
    ("  Couple   kissing. ", "a photo of couple kissing."),
    ("A photo of a dog", "a photo of a dog."),
    ("a close-up photo of a man", "a close-up photo of a man."),
])
def test_format_prompt(query, expected):
    assert format_prompt(query) == expected


def test_format_prompt_rejects_empty():
    with pytest.raises(ValueError):
        format_prompt("  ")


def test_to_rgb_array_handles_gray_rgba_and_files(tmp_path):
    gray = np.full((10, 12), 128, np.uint8)
    assert to_rgb_array(gray).shape == (10, 12, 3)
    assert to_rgb_array(np.zeros((4, 4, 4), np.uint8)).shape == (4, 4, 3)
    assert to_rgb_array(np.ones((4, 4, 3), np.float32)).max() == 255
    p = tmp_path / "g.jpg"
    cv2.imwrite(str(p), gray)
    arr = to_rgb_array(p)
    assert arr.shape == (10, 12, 3) and arr.dtype == np.uint8


def test_siglip_embedder_is_lazy_and_satisfies_protocol():
    emb = SiglipEmbedder("does/not-exist")
    assert emb._model is None  # constructing must not load or download anything
    assert isinstance(emb, ImageTextEmbedder)


# -- faces -----------------------------------------------------------------------------------------------

def _identities(rng, n_people=4, per=20, d=128, noise=0.8):
    """Synthetic identities: same-person cosine ~0.6, different people ~0."""
    centers = _unit(rng, n_people, d)
    embs = np.concatenate([l2_normalize(c + noise * rng.normal(size=(per, d)) / np.sqrt(d)) for c in centers])
    truth = np.repeat(np.arange(n_people), per)
    return embs, truth


def _purity(labels, truth):
    ok = total = 0
    for c in set(labels.tolist()) - {-1}:
        members = truth[labels == c]
        ok += np.bincount(members).max()
        total += members.size
    return ok / max(total, 1)


def test_cluster_faces_recovers_identities():
    rng = np.random.default_rng(3)
    embs, truth = _identities(rng)
    labels = cluster_faces(embs)
    assert _purity(labels, truth) == 1.0
    assert len(set(labels.tolist()) - {-1}) == 4
    assert (labels >= 0).mean() > 0.9


def test_cluster_faces_noise_and_ordering():
    rng = np.random.default_rng(4)
    big, _ = _identities(rng, n_people=1, per=30)
    small, _ = _identities(rng, n_people=1, per=10)
    lone = _unit(rng, 2, 128)  # unrelated singletons -> noise
    labels = cluster_faces(np.concatenate([small, lone, big]), min_cluster_size=3)
    assert set(labels[10:12].tolist()) == {-1}
    assert np.all(labels[12:] == 0)  # largest cluster gets label 0
    assert np.all(labels[:10] == 1)


def test_cluster_faces_edge_cases():
    assert cluster_faces(np.zeros((0, 128))).shape == (0,)
    assert cluster_faces(np.ones((1, 128)), min_cluster_size=1).tolist() == [0]
    assert cluster_faces(np.ones((2, 128)), min_cluster_size=3).tolist() == [-1, -1]


def test_cluster_faces_trims_far_members():
    rng = np.random.default_rng(5)
    embs, _ = _identities(rng, n_people=1, per=20, noise=0.3)
    labels_loose = cluster_faces(embs, threshold=0.0, min_centroid_sim=None)
    labels_strict = cluster_faces(embs, threshold=0.0, min_centroid_sim=1.01)
    assert (labels_loose >= 0).all()
    assert (labels_strict == -1).all()


def test_cluster_centroids_and_suggest_matches():
    rng = np.random.default_rng(6)
    embs, truth = _identities(rng, n_people=3)
    labels = cluster_faces(embs)
    ids, cents = cluster_centroids(embs, labels)
    assert cents.shape == (3, 128)
    np.testing.assert_allclose(np.linalg.norm(cents, axis=1), 1.0, rtol=1e-5)
    perm = cents[[2, 0, 1]] + 0.02 * rng.normal(size=cents.shape)
    pairs = suggest_matches(cents, perm, threshold=0.5)
    assert sorted((a, b) for a, b, _ in pairs) == [(0, 1), (1, 2), (2, 0)]
    assert all(s >= 0.5 for *_, s in pairs)
    assert suggest_matches(cents, np.zeros((0, 128))) == []


def test_make_cluster_sheet_and_crop(tmp_path):
    img = np.random.default_rng(7).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    crop = crop_face(img, (150, 100, 30, 30), size=64)  # partly outside -> padded
    assert crop.shape == (64, 64, 3)
    rng = np.random.default_rng(8)
    embs, _ = _identities(rng, n_people=3, per=8)
    labels = cluster_faces(embs)
    crops = [crop] * len(labels)
    paths = make_cluster_sheet(crops, labels, tmp_path / "sheet.jpg", embeddings=embs, clusters_per_sheet=2,
                               show_outliers=2, per_cluster=6)
    assert [p.name for p in paths] == ["sheet.jpg", "sheet_p2.jpg"]
    assert cv2.imread(str(paths[0])) is not None


def test_model_file_validation_rejects_lfs_pointer(tmp_path):
    p = tmp_path / YUNET.filename
    p.write_bytes(b"version https://git-lfs.github.com/spec/v1\n" + b"x" * 200_000)
    assert not is_valid_model_file(p, YUNET)
    p.write_bytes(b"\x08\x07" + b"\0" * 200_000)
    assert is_valid_model_file(p, YUNET)
    assert not is_valid_model_file(p, SFACE)  # too small for SFace
