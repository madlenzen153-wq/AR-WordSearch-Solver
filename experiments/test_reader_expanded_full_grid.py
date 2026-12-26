
import sys
import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import (
    match_glyph,
    prepare_template_bank
)
from ar_wordsearch.search.engine import load_words, search_words


OCR_DIR = PROJECT_ROOT / "results" / "ocr"
WORDS_FILE = PROJECT_ROOT / "data" / "words.txt"

OUTPUT_CSV = OCR_DIR / "reader_expanded_predictions.csv"
OUTPUT_GRID = OCR_DIR / "recognized_grid_reader.txt"


def find_glyph_files():
    files = {}

    for path in OCR_DIR.rglob("cell_*.png"):
        parts = path.stem.split("_")

        if len(parts) != 3:
            continue

        try:
            row = int(parts[1])
            col = int(parts[2])
        except ValueError:
            continue

        files[(row, col)] = path

    return files


def main():

    # 1. Generate templates once
    print("Generating templates...")

    template_start = time.perf_counter()
    templates = generate_templates()
    template_generation_time = time.perf_counter() - template_start

    print(
        "Total templates:",
        sum(len(v) for v in templates.values())
    )

    # 2. Prepare optimized template bank once
    print("\nPreparing optimized template bank...")

    preparation_start = time.perf_counter()
    prepared_templates = prepare_template_bank(templates)
    preparation_time = time.perf_counter() - preparation_start

    glyph_files = find_glyph_files()

    print("\nGlyph images found:", len(glyph_files))

    if len(glyph_files) != 100:
        raise RuntimeError(
            f"Expected 100 glyph images, found {len(glyph_files)}"
        )

    grid = [["" for _ in range(10)] for _ in range(10)]
    records = []

    # 3. Recognize all cells using the prepared bank
    matching_start = time.perf_counter()

    for (row, col), path in sorted(glyph_files.items()):

        glyph = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if glyph is None:
            raise RuntimeError(f"Cannot read {path}")

        predictions = match_glyph(
            glyph,
            templates,
            top_k=3,
            prepared_templates=prepared_templates
        )

        letter, score = predictions[0]
        grid[row][col] = letter

        records.append({
            "row": row,
            "col": col,
            "letter": letter,
            "score": score,
            "second": predictions[1][0],
            "second_score": predictions[1][1],
            "third": predictions[2][0],
            "third_score": predictions[2][1],
        })

    matching_time = time.perf_counter() - matching_start

    total_time = (
        template_generation_time
        + preparation_time
        + matching_time
    )

    # 4. Save predictions
    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    # 5. Save recognized grid
    grid_lines = [" ".join(row) for row in grid]

    OUTPUT_GRID.write_text(
        "\n".join(grid_lines),
        encoding="utf-8"
    )

    print("\n========== READER OCR GRID ==========")

    for line in grid_lines:
        print(line)

    print("\n========== PERFORMANCE ==========")

    print(f"Cells processed: {len(records)}")

    print(
        f"Template generation: "
        f"{template_generation_time * 1000:.2f} ms"
    )

    print(
        f"Template preparation: "
        f"{preparation_time * 1000:.2f} ms"
    )

    print(
        f"Total matching time: "
        f"{matching_time * 1000:.2f} ms"
    )

    print(
        f"Average per cell: "
        f"{matching_time * 1000 / len(records):.2f} ms"
    )

    print(
        f"Total time including setup: "
        f"{total_time * 1000:.2f} ms"
    )

    # 6. Search words
    words = load_words(WORDS_FILE)
    found, not_found = search_words(grid, words)

    print("\n========== WORD SEARCH ==========")

    print("\nFOUND:")
    for match in found:
        print(match)

    print("\nNOT FOUND:")
    for word in not_found:
        print(word)

    print("\nSaved CSV:", OUTPUT_CSV)
    print("Saved grid:", OUTPUT_GRID)


if __name__ == "__main__":
    main()
