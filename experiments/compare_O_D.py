
import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from ar_wordsearch.ocr.templates import generate_templates


# Paths and test cells
OCR_RESULTS = PROJECT_ROOT / "results" / "ocr"
CELLS = [(9, 8), (4, 7)]

# Generate A-Z templates
templates = generate_templates()


def symmetry_score(image):
    """
    Measure left-right symmetry.
    Higher score means more symmetric.
    """
    image = image.astype(np.float32)

    mirrored = cv2.flip(image, 1)

    difference = np.mean(
        np.abs(image - mirrored)
    )

    return 1.0 - difference / 255.0


# Test suspicious cells
for row, col in CELLS:

    path = OCR_RESULTS / f"cell_{row}_{col}.png"

    glyph = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if glyph is None:
        print(f"Could not load: {path}")
        continue

    print(f"\n========== Cell ({row}, {col}) ==========")

    # Symmetry of extracted glyph
    glyph_symmetry = symmetry_score(glyph)

    print(
        f"Extracted glyph symmetry: "
        f"{glyph_symmetry:.4f}"
    )

    panels = [glyph]

    # Compare O and D
    for letter in ["O", "D"]:

        variants = templates[letter]

        results = []

        for index, template in enumerate(variants):

            template = template.astype(np.uint8)

            # Template matching score
            tm_score = cv2.matchTemplate(
                glyph,
                template,
                cv2.TM_CCOEFF_NORMED
            )[0, 0]

            # Template symmetry score
            sym_score = symmetry_score(template)

            results.append(
                (float(tm_score), float(sym_score), index)
            )

        # Select the template with the highest TM score
        best = max(
            results,
            key=lambda item: item[0]
        )

        best_tm, best_symmetry, best_index = best

        print(f"\nLetter: {letter}")
        print(f"TM score: {best_tm:.4f}")
        print(f"Template symmetry: {best_symmetry:.4f}")
        print(f"Template variant: {best_index}")

        best_template = variants[best_index].astype(np.uint8)

        panels.append(best_template)

    # Save visual comparison: extracted glyph | O | D
    comparison = np.hstack(panels)

    output_path = (
        OCR_RESULTS / f"comparison_{row}_{col}.png"
    )

    cv2.imwrite(str(output_path), comparison)

    print(f"\nSaved: {output_path}")

print("\nExperiment completed.")
