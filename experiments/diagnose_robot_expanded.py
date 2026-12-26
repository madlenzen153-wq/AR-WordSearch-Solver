
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GRID_FILE = PROJECT_ROOT / "results" / "ocr" / "recognized_grid_expanded.txt"

grid = [
    line.split()
    for line in GRID_FILE.read_text(encoding="utf-8").splitlines()
]

word = "ROBOT"

directions = {
    "RIGHT": (0, 1),
    "LEFT": (0, -1),
    "DOWN": (1, 0),
    "UP": (-1, 0),
    "DOWN_RIGHT": (1, 1),
    "DOWN_LEFT": (1, -1),
    "UP_RIGHT": (-1, 1),
    "UP_LEFT": (-1, -1),
}

results = []

rows = len(grid)
cols = len(grid[0])

for r in range(rows):
    for c in range(cols):
        for direction, (dr, dc) in directions.items():

            end_r = r + (len(word) - 1) * dr
            end_c = c + (len(word) - 1) * dc

            if not (0 <= end_r < rows and 0 <= end_c < cols):
                continue

            letters = [
                grid[r + i * dr][c + i * dc]
                for i in range(len(word))
            ]

            candidate = "".join(letters)

            mismatches = sum(
                a != b for a, b in zip(candidate, word)
            )

            results.append({
                "candidate": candidate,
                "errors": mismatches,
                "start": (r, c),
                "end": (end_r, end_c),
                "direction": direction,
            })

results.sort(key=lambda item: item["errors"])

print("========== CLOSEST ROBOT PATHS ==========")

for item in results[:10]:
    print(
        f"{item['candidate']} | "
        f"errors={item['errors']} | "
        f"start={item['start']} | "
        f"end={item['end']} | "
        f"direction={item['direction']}"
    )
