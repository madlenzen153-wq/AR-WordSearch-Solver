
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.grid.cell_map import (
    build_cell_map,
    draw_cell_map,
    extract_cell,
)

IMAGE_PATH = (
    PROJECT_ROOT / "results" /
    "rectification" / "rectified_grid.png"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "cell_map"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# This example is known to contain a 10x10 grid.
rows = 10
cols = 10

centers, neighbors = build_cell_map(
    image.shape, rows, cols
)

visualization = draw_cell_map(
    image, centers, rows, cols
)

cv2.imwrite(
    str(OUTPUT_DIR / "cell_map_visualization.png"),
    visualization
)

# Extract the first cell
first_cell = extract_cell(image, 0, 0, rows, cols)

cv2.imwrite(
    str(OUTPUT_DIR / "first_cell.png"),
    first_cell
)

print("Grid dimensions:", rows, "x", cols)
print("Centers shape:", centers.shape)
print("Cell (0,0) center:", centers[0, 0])
print("Cell (0,0) neighbors:", neighbors[(0, 0)])
print("Cell (5,5) neighbors:", neighbors[(5, 5)])
print("First cell image shape:", first_cell.shape)

print("Results saved to:", OUTPUT_DIR)
