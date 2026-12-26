
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from ar_wordsearch.ocr.templates import (
    FONT_STYLES,
    normalize_glyph,
)


# ==========================================
# Configuration
# ==========================================

OCR_RESULTS = PROJECT_ROOT / "results" / "ocr"

CELLS = [
    (9, 8),
    (4, 7),
]

FONT_SCALES = [1.5, 1.8, 2.1, 2.4]
THICKNESSES = [1, 2, 3]

CANVAS_SIZE = 100
OUTPUT_SIZE = 32


# ==========================================
# Generate expanded templates
# ==========================================

def generate_expanded_templates():
    """
    Generate 48 templates per letter:
    4 font styles x 4 scales x 3 thicknesses.

    Total: 1248 templates.
    """

    templates = {}

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":

        templates[letter] = []

        for font_name, font_face in FONT_STYLES.items():

            for scale in FONT_SCALES:

                for thickness in THICKNESSES:

                    canvas = np.zeros(
                        (CANVAS_SIZE, CANVAS_SIZE),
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

                    normalized = normalize_glyph(
                        binary,
                        OUTPUT_SIZE
                    )

                    templates[letter].append(normalized)

    return templates


# ==========================================
# Match glyph against templates
# ==========================================

def get_best_score(glyph, variants):

    best_score = -1.0
    best_index = -1
    best_template = None

    for index, template in enumerate(variants):

        score = cv2.matchTemplate(
            glyph,
            template,
            cv2.TM_CCOEFF_NORMED
        )[0, 0]

        if np.isfinite(score) and score > best_score:

            best_score = float(score)
            best_index = index
            best_template = template

    return best_score, best_index, best_template


# ==========================================
# Main experiment
# ==========================================

def main():

    print("Generating expanded templates...")

    templates = generate_expanded_templates()

    total = sum(
        len(variants)
        for variants in templates.values()
    )

    print(f"Total templates: {total}")
    print(f"Templates per letter: {len(templates['O'])}")

    output_dir = OCR_RESULTS / "expanded_comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    for row, col in CELLS:

        print("\n" + "=" * 45)
        print(f"Cell ({row}, {col})")
        print("=" * 45)

        glyph_path = OCR_RESULTS / f"cell_{row}_{col}.png"

        glyph = cv2.imread(
            str(glyph_path),
            cv2.IMREAD_GRAYSCALE
        )

        if glyph is None:
            print(f"Could not load: {glyph_path}")
            continue

        scores = {}

        for letter in ["O", "D"]:

            score, index, best_template = get_best_score(
                glyph,
                templates[letter]
            )

            scores[letter] = score

            print(f"\nLetter: {letter}")
            print(f"Best TM score: {score:.4f}")
            print(f"Best template index: {index}")

            if best_template is not None:

                template_path = (
                    output_dir /
                    f"cell_{row}_{col}_{letter}.png"
                )

                cv2.imwrite(
                    str(template_path),
                    best_template
                )

        # Compare O and D
        difference = scores["O"] - scores["D"]

        print("\nComparison:")
        print(f"O score: {scores['O']:.4f}")
        print(f"D score: {scores['D']:.4f}")
        print(f"O - D: {difference:.4f}")

        if difference > 0:
            print("Expanded templates prefer: O")
        elif difference < 0:
            print("Expanded templates prefer: D")
        else:
            print("Both letters have equal scores")

        # Save visual comparison
        comparison = np.hstack([
            glyph,
            cv2.imread(
                str(output_dir / f"cell_{row}_{col}_O.png"),
                cv2.IMREAD_GRAYSCALE
            ),
            cv2.imread(
                str(output_dir / f"cell_{row}_{col}_D.png"),
                cv2.IMREAD_GRAYSCALE
            ),
        ])

        comparison_path = (
            output_dir /
            f"comparison_{row}_{col}.png"
        )

        cv2.imwrite(
            str(comparison_path),
            comparison
        )

        print(f"Saved comparison: {comparison_path}")

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
