
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.ocr.reader import extract_glyph
from ar_wordsearch.ocr.templates import generate_templates

grid = cv2.imread(
    str(ROOT / "results/rectification/rectified_grid.png"),
    cv2.IMREAD_GRAYSCALE
)

if grid is None:
    raise FileNotFoundError("Rectified grid not found")

cell = grid[0:80, 0:80]

glyph = extract_glyph(cell)
templates = generate_templates()

print("Cell shape:", cell.shape)
print("Glyph shape:", glyph.shape)
print("Glyph foreground pixels:", np.count_nonzero(glyph))

for i, template in enumerate(templates["E"]):
    difference = np.mean(
        np.abs(
            glyph.astype(np.float32)
            - template.astype(np.float32)
        )
    )

    print(f"E template {i}: difference = {difference:.2f}")

cv2.imwrite(
    str(ROOT / "results/ocr/diagnostic_glyph.png"),
    glyph
)

print("Diagnostic image saved.")
