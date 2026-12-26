
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import (
    generate_templates,
    save_templates,
)
from ar_wordsearch.ocr.reader import recognize_cell

GRID_PATH = (
    PROJECT_ROOT / "results" /
    "rectification" / "rectified_grid.png"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr"
TEMPLATE_DIR = OUTPUT_DIR / "templates"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

grid = cv2.imread(
    str(GRID_PATH),
    cv2.IMREAD_GRAYSCALE
)

if grid is None:
    raise FileNotFoundError(GRID_PATH)

# Generate A-Z templates
templates = generate_templates()

save_templates(templates, TEMPLATE_DIR)

# The first cell is E (row 0, column 0)
cell = grid[0:80, 0:80]

predictions, glyph = recognize_cell(
    cell,
    templates,
    top_k=3
)

cv2.imwrite(
    str(OUTPUT_DIR / "first_glyph.png"),
    glyph
)

print("Expected letter: E")
print("Top 3 predictions:")

for letter, confidence in predictions:
    print(f"{letter}: {confidence:.4f}")

print("\nTemplate count:", sum(
    len(items) for items in templates.values()
))

print("Results saved to:", OUTPUT_DIR)
