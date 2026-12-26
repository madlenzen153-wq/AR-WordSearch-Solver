from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.detector import order_corners
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.tracking import LKTracker

ROOT = Path(__file__).resolve().parent.parent
IMAGE = ROOT / "test_images_8x8" / "puzzle_8x8.png"
WORDS = ROOT / "test_images_8x8" / "words_8x8.txt"


@pytest.fixture(scope="module")
def pipeline():
    return WordSearchPipeline(WORDS)


def on_desk(image):
    return cv2.copyMakeBorder(image, 200, 200, 200, 200,
                              cv2.BORDER_CONSTANT, value=(70, 100, 140))


@pytest.mark.parametrize("angle", [0, 45, 90, 180, 270])
def test_grid_is_solved_at_any_rotation(pipeline, angle):
    image = on_desk(cv2.imread(str(IMAGE)))
    h, w = image.shape[:2]
    side = int(np.hypot(h, w))
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    matrix[:, 2] += ((side - w) / 2, (side - h) / 2)
    rotated = cv2.warpAffine(image, matrix, (side, side),
                             borderValue=(70, 100, 140))

    result = pipeline.process_image(rotated)

    assert result["success"]
    assert len(result["found"]) == len(pipeline.words)


def test_text_page_is_rejected(pipeline):
    page = np.full((720, 1280, 3), 90, np.uint8)
    cv2.rectangle(page, (300, 50), (900, 680), (255, 255, 255), -1)
    for i in range(12):
        cv2.putText(page, "the quick brown fox jumps over",
                    (330, 100 + i * 45), 0, 1, (0, 0, 0), 2)

    assert not pipeline.process_image(page)["success"]


def test_order_corners_on_diamond():
    ordered = order_corners([(50, 0), (100, 50), (50, 100), (0, 50)])

    assert len({tuple(p) for p in ordered}) == 4


def test_tracker_follows_a_shift():
    gray = cv2.cvtColor(cv2.imread(str(IMAGE)), cv2.COLOR_BGR2GRAY)
    gray = cv2.copyMakeBorder(gray, 50, 50, 50, 50,
                              cv2.BORDER_CONSTANT, value=128)
    h, w = gray.shape
    corners = np.float32([[60, 60], [w - 60, 60],
                          [w - 60, h - 60], [60, h - 60]])
    tracker = LKTracker()
    assert tracker.initialize(gray, corners)

    moved = cv2.warpAffine(gray, np.float32([[1, 0, 8], [0, 1, 5]]), (w, h))
    result = tracker.update(moved)

    assert result["success"]
    assert np.allclose(result["corners"], corners + (8, 5), atol=1.5)
