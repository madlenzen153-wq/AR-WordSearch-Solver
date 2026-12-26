
import sys
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from ar_wordsearch.ocr.templates import (
    generate_templates,
    FONT_STYLES,
    normalize_glyph,
)


OCR_DIR = PROJECT_ROOT / "results" / "ocr"

CSV_INPUT = OCR_DIR / "all_predictions.csv"
CSV_OUTPUT = OCR_DIR / "ocr_versions_comparison.csv"

FONT_SCALES = [1.5, 1.8, 2.1, 2.4]
THICKNESSES = [1, 2, 3]


def generate_expanded_templates():

    templates = {}

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":

        templates[letter] = []

        for font_name, font_face in FONT_STYLES.items():

            for scale in FONT_SCALES:

                for thickness in THICKNESSES:

                    canvas = np.zeros(
                        (100, 100),
                        dtype=np.uint8
                    )

                    cv2.putText(
                        canvas,
                        letter,
                        (10, 80),
                        font_face,
                        scale,
                        255,
                        thickness,
                        cv2.LINE_AA
                    )

                    _, binary = cv2.threshold(
                        canvas,
                        127,
                        255,
                        cv2.THRESH_BINARY
                    )

                    normalized = normalize_glyph(binary, 32)

                    templates[letter].append(normalized)

    return templates


def match_expanded(glyph, templates):

    scores = []

    for letter, variants in templates.items():

        best_score = -1.0

        for template in variants:

            score = cv2.matchTemplate(
                glyph,
                template,
                cv2.TM_CCOEFF_NORMED
            )[0, 0]

            if np.isfinite(score):
                best_score = max(best_score, float(score))

        scores.append((letter, best_score))

    scores.sort(key=lambda item: item[1], reverse=True)

    return scores[0]


def main():

    print("Loading original templates...")
    original_templates = generate_templates()

    print("Generating expanded templates...")
    expanded_templates = generate_expanded_templates()

    with open(CSV_INPUT, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    results = []

    for item in rows:

        row = int(item["row"])
        col = int(item["col"])

        glyph_path = OCR_DIR / f"cell_{row}_{col}.png"

        glyph = cv2.imread(
            str(glyph_path),
            cv2.IMREAD_GRAYSCALE
        )

        if glyph is None:
            print(f"Missing glyph: {glyph_path}")
            continue

        # Original OCR prediction
        old_letter = item["letter"]
        old_score = float(item["confidence"])

        # Expanded OCR prediction
        new_letter, new_score = match_expanded(
            glyph,
            expanded_templates
        )

        results.append({
            "row": row,
            "col": col,
            "old_letter": old_letter,
            "old_score": old_score,
            "new_letter": new_letter,
            "new_score": new_score,
            "changed": old_letter != new_letter,
        })

    # Save comparison
    fieldnames = [
        "row",
        "col",
        "old_letter",
        "old_score",
        "new_letter",
        "new_score",
        "changed",
    ]

    with open(CSV_OUTPUT, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    changed = sum(item["changed"] for item in results)

    print("\n========== COMPARISON SUMMARY ==========")
    print(f"Cells processed: {len(results)}")
    print(f"Predictions changed: {changed}")
    print(f"Predictions unchanged: {len(results) - changed}")

    print("\nChanged cells:")

    for item in results:

        if item["changed"]:

            print(
                f"({item['row']},{item['col']}): "
                f"{item['old_letter']} -> {item['new_letter']} "
                f"| old={item['old_score']:.4f} "
                f"| new={item['new_score']:.4f}"
            )

    print(f"\nSaved comparison to: {CSV_OUTPUT}")


if __name__ == "__main__":
    main()
