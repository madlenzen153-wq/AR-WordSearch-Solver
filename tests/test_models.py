
import numpy as np

from ar_wordsearch.models import (
    GridDetection,
    CellPrediction,
    WordMatch,
    TrackerOutput,
)


def test_cell_prediction():
    prediction = CellPrediction(
        row=0,
        col=1,
        top3=[("A", 0.95), ("R", 0.80), ("P", 0.60)]
    )

    assert prediction.row == 0
    assert prediction.col == 1
    assert prediction.top3[0][0] == "A"


def test_word_match():
    match = WordMatch(
        word="CAMERA",
        found=True,
        doubtful=False,
        start=(0, 0),
        direction=(0, 1),
        cells=[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]
    )

    assert match.found
    assert len(match.cells) == 6


def test_grid_detection():
    grid = GridDetection(
        found=True,
        corners_4x2=np.zeros((4, 2)),
        H=np.eye(3),
        H_inv=np.eye(3),
        rows=10,
        cols=10,
        warped_gray=np.zeros((800, 800), dtype=np.uint8),
        cell_centers=np.zeros((10, 10, 2)),
        neighbors={}
    )

    assert grid.rows == 10
    assert grid.cols == 10
    assert grid.H.shape == (3, 3)


def test_tracker_output():
    tracker = TrackerOutput(
        state="LOCK",
        H_smooth=np.eye(3),
        H_inv_smooth=np.eye(3),
        occlusion_mask_warped=np.zeros((800, 800), dtype=np.uint8),
        reproj_error=0.5,
        full_detect_used=False
    )

    assert tracker.state == "LOCK"
    assert not tracker.full_detect_used
