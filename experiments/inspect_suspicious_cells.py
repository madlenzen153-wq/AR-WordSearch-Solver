
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "results" / "ocr" / "all_predictions.csv"

# الخلايا التي نريد فحصها
CELLS = [
    (9, 8),  # O في CORNER
    (4, 7),  # O في VISION
    (1, 4),  # R في ROBOT
    (2, 4),  # O في ROBOT
    (4, 4),  # O في ROBOT
]

with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    predictions = {
        (int(row["row"]), int(row["col"])): row
        for row in reader
    }

for cell in CELLS:
    row, col = cell
    result = predictions[cell]

    print(f"\nCell ({row}, {col})")
    print(f"Best:   {result['letter']} - {float(result['confidence']):.4f}")
    print(f"Second: {result['second']} - {float(result['second_score']):.4f}")
    print(f"Third:  {result['third']} - {float(result['third_score']):.4f}")
