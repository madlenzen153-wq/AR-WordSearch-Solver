
import sys
import csv
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import recognize_cell
from ar_wordsearch.grid.cell_map import extract_cell

GRID_PATH = (
    PROJECT_ROOT / "results" /
    "rectification" / "rectified_grid.png"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

grid = cv2.imread(str(GRID_PATH), cv2.IMREAD_GRAYSCALE)

if grid is None:
    raise FileNotFoundError(GRID_PATH)

ROWS = 10
COLS = 10

templates = generate_templates()

recognized_grid = []
all_predictions = []

for r in range(ROWS):
    row_letters = []

    for c in range(COLS):
        cell = extract_cell(grid, r, c, ROWS, COLS)

        try:
            predictions, glyph = recognize_cell(
                cell, templates, top_k=3
            )

            best_letter, confidence = predictions[0]
            row_letters.append(best_letter)

            all_predictions.append({
                "row": r,
                "col": c,
                "letter": best_letter,
                "confidence": confidence,
                "second": predictions[1][0],
                "second_score": predictions[1][1],
                "third": predictions[2][0],
                "third_score": predictions[2][1],
            })

            cv2.imwrite(
                str(OUTPUT_DIR / f"cell_{r}_{c}.png"),
                glyph
            )

        except ValueError as error:
            row_letters.append("?")
            print(f"Warning at ({r},{c}): {error}")

    recognized_grid.append(row_letters)

# Print recognized matrix
print("\nRecognized 10x10 Grid:\n")

for row in recognized_grid:
    print(" ".join(row))

# Save predictions
csv_path = OUTPUT_DIR / "all_predictions.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=all_predictions[0].keys()
    )
    writer.writeheader()
    writer.writerows(all_predictions)

# Save recognized matrix
with open(
    OUTPUT_DIR / "recognized_grid.txt",
    "w",
    encoding="utf-8"
) as file:
    for row in recognized_grid:
        file.write(" ".join(row) + "\n")

print("\nTotal cells:", ROWS * COLS)
print("Successfully processed:", len(all_predictions))
print("Unprocessed:", ROWS * COLS - len(all_predictions))
print("Results saved to:", OUTPUT_DIR)
