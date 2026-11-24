import cv2
import numpy as np

from movie_editor.stages import has_burned_subtitles


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 160, size=(288, 384, 3), dtype=np.uint8)
    return cv2.GaussianBlur(img, (9, 9), 0)


def _subtitle(img, text):
    for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
        cv2.putText(img, text, (40 + dx, 250 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(img, text, (40, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def test_detects_outlined_subtitle():
    assert has_burned_subtitles(_subtitle(_frame(), "Voce vai descobrir, meu caro amigo."))


def test_detects_short_subtitle():
    assert has_burned_subtitles(_subtitle(_frame(1), "Me da essa faca!"))


def test_clean_frames_and_bright_areas_not_flagged():
    assert not has_burned_subtitles(_frame(2))
    img = _frame(3)
    cv2.rectangle(img, (100, 220), (250, 270), (250, 250, 250), -1)  # bright object, no outlined text
    assert not has_burned_subtitles(img)
