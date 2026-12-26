
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class GridDetection:
    found: bool
    corners_4x2: np.ndarray
    H: np.ndarray
    H_inv: np.ndarray
    rows: int
    cols: int
    warped_gray: np.ndarray
    cell_centers: np.ndarray
    neighbors: Dict[Tuple[int, int], List[Tuple[int, int]]]


@dataclass
class CellPrediction:
    row: int
    col: int
    top3: List[Tuple[str, float]]


@dataclass
class WordMatch:
    word: str
    found: bool
    doubtful: bool
    start: Tuple[int, int]
    direction: Tuple[int, int]
    cells: List[Tuple[int, int]]


@dataclass
class TrackerOutput:
    state: str
    H_smooth: np.ndarray
    H_inv_smooth: np.ndarray
    occlusion_mask_warped: np.ndarray
    reproj_error: float
    full_detect_used: bool
