
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import (
    prepare_template_bank,
    match_glyph
)


def main():
    print("Generating templates...")
    templates = generate_templates()

    print("Preparing template bank...")
    bank = prepare_template_bank(templates)

    rotations = {
        0: cv2.ROTATE_90_CLOCKWISE,  # لن نستخدمها للزاوية صفر
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE
    }

    print("\n========== OCR ROTATION TEST ==========")

    for angle in rotations:
        correct = 0
        total = 0
        errors = []

        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            # نستخدم قالباً أساسياً معروف الحرف
            original_glyph = templates[letter][0].copy()

            if angle == 0:
                rotated_glyph = original_glyph
            else:
                rotated_glyph = cv2.rotate(
                    original_glyph,
                    rotations[angle]
                )

            predictions = match_glyph(
                rotated_glyph,
                templates,
                top_k=3,
                prepared_templates=bank
            )

            predicted = predictions[0][0]
            total += 1

            if predicted == letter:
                correct += 1
            else:
                errors.append(
                    (letter, predicted, predictions[0][1])
                )

        accuracy = correct / total * 100

        print(f"\nRotation: {angle} degrees")
        print(f"Correct: {correct}/{total}")
        print(f"Accuracy: {accuracy:.2f}%")

        if errors:
            print("Errors:")
            for expected, predicted, score in errors:
                print(
                    f"  Expected: {expected}, "
                    f"Predicted: {predicted}, "
                    f"Score: {score:.4f}"
                )


if __name__ == "__main__":
    main()
