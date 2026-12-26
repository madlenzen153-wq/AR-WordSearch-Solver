
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.grid.rectifier import rectify_grid

IMAGE_PATH = PROJECT_ROOT / "data" / "example_1.png"
OUTPUT_DIR = PROJECT_ROOT / "results" / "rectification"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# Corners detected in the previous experiment
corners = np.array([
    [89, 239],
    [1150, 239],
    [1150, 1300],
    [89, 1300]
], dtype=np.float32)

warped, H, H_inv, refined = rectify_grid(
    image,
    corners,
    output_size=800
)

cv2.imwrite(
    str(OUTPUT_DIR / "rectified_grid.png"),
    warped
)

# Verify inverse transformation
original_points = refined.reshape(-1, 1, 2).astype(np.float32)

projected = cv2.perspectiveTransform(
    original_points, H
)

recovered = cv2.perspectiveTransform(
    projected, H_inv
)

reprojection_error = np.mean(
    np.linalg.norm(
        original_points.reshape(-1, 2)
        - recovered.reshape(-1, 2),
        axis=1
    )
)

print("Warped image shape:", warped.shape)
print("Homography matrix:\n", H)
print("Inverse homography:\n", H_inv)
print("Reprojection error:", reprojection_error)

print("Saved to:", OUTPUT_DIR)
