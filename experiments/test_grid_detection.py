
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.grid.detector import get_quad_candidates

IMAGE_PATH = PROJECT_ROOT / "data" / "example_1.png"
OUTPUT_DIR = PROJECT_ROOT / "results" / "grid_detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# 2. Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Reduce small noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# 4. Detect edges
edges = cv2.Canny(blurred, 50, 150)

# 5. Connect nearby edge fragments
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT, (3, 3)
)

closed = cv2.morphologyEx(
    edges,
    cv2.MORPH_CLOSE,
    kernel
)

# 6. Find quadrilateral candidates
candidates = get_quad_candidates(
    closed,
    min_area=image.shape[0] * image.shape[1] * 0.02
)

print(f"Image size: {image.shape[1]} x {image.shape[0]}")
print(f"Quadrilateral candidates found: {len(candidates)}")

# Save intermediate images
cv2.imwrite(str(OUTPUT_DIR / "gray.png"), gray)
cv2.imwrite(str(OUTPUT_DIR / "edges.png"), edges)
cv2.imwrite(str(OUTPUT_DIR / "closed.png"), closed)

# 7. Draw all candidates
visualization = image.copy()

for index, candidate in enumerate(candidates):
    corners = candidate["corners"].astype(int)

    cv2.polylines(
        visualization,
        [corners],
        True,
        (0, 255, 0),
        2
    )

    center = corners.mean(axis=0).astype(int)

    cv2.putText(
        visualization,
        f"Candidate {index + 1}",
        tuple(center),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    print(
        f"Candidate {index + 1}: "
        f"area={candidate['area']:.1f}, "
        f"corners={corners.tolist()}"
    )

cv2.imwrite(
    str(OUTPUT_DIR / "candidates.png"),
    visualization
)

print("\nSaved results to:", OUTPUT_DIR)
