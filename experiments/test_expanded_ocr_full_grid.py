
import sys
import re
from pathlib import Path

import cv2
import numpy as np
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import FONT_STYLES, normalize_glyph
from ar_wordsearch.search.engine import load_words, search_words


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

OCR_DIR = PROJECT_ROOT / "results" / "ocr"
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_CSV = OCR_DIR / "expanded_full_grid.csv"
OUTPUT_GRID = OCR_DIR / "recognized_grid_expanded.txt"

# --------------------------------------------------
# 2. Generate expanded templates
# --------------------------------------------------

def generate_expanded_templates(output_size=32):
    templates = {}

    scales = [1.5, 1.8, 2.1, 2.4]
    thicknesses = [1, 2, 3]

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        templates[letter] = []

        for font_name, font_face in FONT_STYLES.items():
            for scale in scales:
                for thickness in thicknesses:

                    canvas = np.zeros((80, 80), dtype=np.uint8)

                    cv2.putText(
                        canvas,
                        letter,
                        (5, 65),
                        font_face,
                        scale,
                        255,
                        thickness,
                        cv2.LINE_AA
                    )

                    _, binary = cv2.threshold(
                        canvas, 127, 255, cv2.THRESH_BINARY
                    )

                    normalized = normalize_glyph(
                        binary, output_size
                    )

                    templates[letter].append(normalized)

    return templates


# --------------------------------------------------
# 3. Find glyph images
# --------------------------------------------------

def find_glyph_files():
    files = {}

    for path in OCR_DIR.rglob("cell_*.png"):
        match = re.fullmatch(r"cell_(\d+)_(\d+)", path.stem)

        if match:
            row = int(match.group(1))
            col = int(match.group(2))
            files[(row, col)] = path

    return files


# --------------------------------------------------
# 4. Match one glyph against all templates
# --------------------------------------------------

def recognize_glyph(glyph, templates):
    best_letter = None
    best_score = -1.0

    for letter, variants in templates.items():
        for template in variants:

            result = cv2.matchTemplate(
                glyph,
                template,
                cv2.TM_CCOEFF_NORMED
            )

            score = float(result[0][0])

            if score > best_score:
                best_score = score
                best_letter = letter

    return best_letter, best_score


# --------------------------------------------------
# 5. Main experiment
# --------------------------------------------------

def main():

    print("Generating expanded templates...")
    templates = generate_expanded_templates()

    print("Searching for saved glyph images...")
    glyph_files = find_glyph_files()

    print(f"Glyph images found: {len(glyph_files)}")

    if len(glyph_files) != 100:
        raise RuntimeError(
            "Expected 100 glyph images. "
            "Check the location of cell_*.png files."
        )

    grid = [["" for _ in range(10)] for _ in range(10)]
    records = []

    print("Recognizing all cells...")

    for (row, col), path in sorted(glyph_files.items()):

        glyph = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if glyph is None:
            raise RuntimeError(f"Could not read: {path}")

        letter, score = recognize_glyph(glyph, templates)

        grid[row][col] = letter

        records.append({
            "row": row,
            "col": col,
            "letter": letter,
            "score": score,
            "glyph_file": str(path.relative_to(PROJECT_ROOT))
        })

    # --------------------------------------------------
    # 6. Save new grid and CSV
    # --------------------------------------------------

    grid_lines = [" ".join(row) for row in grid]

    OUTPUT_GRID.write_text(
        "\n".join(grid_lines),
        encoding="utf-8"
    )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print("\n========== EXPANDED OCR GRID ==========")

    for line in grid_lines:
        print(line)

    print("\nSaved grid:", OUTPUT_GRID)
    print("Saved CSV:", OUTPUT_CSV)

    # --------------------------------------------------
    # 7. Search words
    # --------------------------------------------------

    words_file = DATA_DIR / "words.txt"
    words = load_words(words_file)

    found, not_found = search_words(grid, words)

    print("\n========== WORD SEARCH RESULTS ==========")

    print("\nFOUND:")
    for match in found:
        print(match)

    print("\nNOT FOUND:")
    for word in not_found:
        print(word)


if __name__ == "__main__":
    main()
