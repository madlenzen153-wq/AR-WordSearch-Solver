
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.search.engine import DIRECTIONS

GRID_PATH = PROJECT_ROOT / "results" / "ocr" / "recognized_grid.txt"

MISSING_WORDS = ["CORNER", "VISION", "ROBOT"]


def load_grid(path):
    with open(path, "r", encoding="utf-8") as file:
        return [
            line.strip().split()
            for line in file
            if line.strip()
        ]


def diagnose_word(grid, word):
    rows = len(grid)
    cols = len(grid[0])
    candidates = []

    for r in range(rows):
        for c in range(cols):
            for direction, (dr, dc) in DIRECTIONS.items():

                end_r = r + (len(word) - 1) * dr
                end_c = c + (len(word) - 1) * dc

                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue

                actual = ""
                mismatches = []

                for i, expected in enumerate(word):
                    rr = r + i * dr
                    cc = c + i * dc
                    found = grid[rr][cc]

                    actual += found

                    if found != expected:
                        mismatches.append(
                            (rr, cc, expected, found)
                        )

                candidates.append({
                    "errors": len(mismatches),
                    "actual": actual,
                    "start": (r, c),
                    "end": (end_r, end_c),
                    "direction": direction,
                    "mismatches": mismatches,
                })

    candidates.sort(key=lambda item: item["errors"])
    return candidates[:5]


def main():
    grid = load_grid(GRID_PATH)

    for word in MISSING_WORDS:
        print(f"\n========== {word} ==========")

        for candidate in diagnose_word(grid, word):
            print(
                f"Candidate: {candidate['actual']} | "
                f"Errors: {candidate['errors']} | "
                f"Start: {candidate['start']} | "
                f"End: {candidate['end']} | "
                f"Direction: {candidate['direction']}"
            )

            for r, c, expected, found in candidate["mismatches"]:
                print(
                    f"  Cell ({r},{c}): "
                    f"Expected {expected}, OCR recognized {found}"
                )


if __name__ == "__main__":
    main()
