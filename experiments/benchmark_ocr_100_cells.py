
import sys
import re
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import (
    match_glyph,
    prepare_template_bank
)

OCR_DIR = PROJECT_ROOT / "results" / "ocr"


def legacy_match_glyph(glyph, templates, top_k=3):
    """Original OpenCV-based implementation."""

    scores = []

    for letter, variants in templates.items():
        best_score = -1.0

        for template in variants:
            result = cv2.matchTemplate(
                glyph,
                template,
                cv2.TM_CCOEFF_NORMED
            )

            score = float(result[0, 0])

            if np.isfinite(score):
                best_score = max(best_score, score)

        scores.append((letter, best_score))

    scores.sort(key=lambda item: item[1], reverse=True)

    return scores[:top_k]


def cell_sort_key(path):
    match = re.search(r"cell_(\d+)_(\d+)\.png", path.name)

    return (int(match.group(1)), int(match.group(2)))


def main():
    print("Generating templates...")
    templates = generate_templates()

    print("Preparing optimized template bank...")
    bank = prepare_template_bank(templates)

    paths = sorted(
        OCR_DIR.glob("cell_*_*.png"),
        key=cell_sort_key
    )

    if len(paths) != 100:
        raise ValueError(
            f"Expected 100 glyph images, found {len(paths)}"
        )

    print(f"\nGlyph images found: {len(paths)}")

    old_times = []
    new_times = []

    same_top1 = 0
    same_top3 = 0
    total_score_difference = 0.0
    max_score_difference = 0.0

    print("\nComparing all cells...")

    for path in paths:
        glyph = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if glyph is None:
            raise ValueError(f"Cannot read {path}")

        start = time.perf_counter()
        old_result = legacy_match_glyph(glyph, templates)
        old_times.append(
            (time.perf_counter() - start) * 1000
        )

        start = time.perf_counter()
        new_result = match_glyph(
            glyph,
            templates,
            prepared_templates=bank
        )
        new_times.append(
            (time.perf_counter() - start) * 1000
        )

        old_letters = [item[0] for item in old_result]
        new_letters = [item[0] for item in new_result]

        if old_letters[0] == new_letters[0]:
            same_top1 += 1

        if old_letters == new_letters:
            same_top3 += 1

        for old_item, new_item in zip(
            old_result, new_result
        ):
            difference = abs(old_item[1] - new_item[1])

            total_score_difference += difference
            max_score_difference = max(
                max_score_difference,
                difference
            )

    old_total = sum(old_times)
    new_total = sum(new_times)

    print("\n========== ACCURACY ==========")
    print(f"Same top-1: {same_top1}/100")
    print(f"Same top-3 ranking: {same_top3}/100")
    print(
        "Mean absolute score difference:",
        f"{total_score_difference / 300:.8f}"
    )
    print(
        "Maximum score difference:",
        f"{max_score_difference:.8f}"
    )

    print("\n========== PERFORMANCE ==========")
    print(f"Old total: {old_total:.2f} ms")
    print(f"New total: {new_total:.2f} ms")

    print(f"Old average: {np.mean(old_times):.2f} ms/cell")
    print(f"New average: {np.mean(new_times):.2f} ms/cell")

    print(f"Old median: {np.median(old_times):.2f} ms/cell")
    print(f"New median: {np.median(new_times):.2f} ms/cell")

    print(f"Speedup: {old_total / new_total:.2f}x")


if __name__ == "__main__":
    main()
