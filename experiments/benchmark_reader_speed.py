
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import match_glyph

OCR_DIR = PROJECT_ROOT / "results" / "ocr"


def main():

    templates = generate_templates()

    glyph_path = OCR_DIR / "cell_4_7.png"

    if not glyph_path.exists():
        raise FileNotFoundError(glyph_path)

    glyph = cv2.imread(
        str(glyph_path),
        cv2.IMREAD_GRAYSCALE
    )

    if glyph is None:
        raise RuntimeError("Could not read glyph image")

    # Warm-up
    for _ in range(5):
        match_glyph(glyph, templates)

    times = []

    for _ in range(30):

        start = time.perf_counter()

        predictions = match_glyph(
            glyph,
            templates,
            top_k=3
        )

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    times.sort()

    print("========== OCR SPEED BENCHMARK ==========")
    print(f"Iterations: {len(times)}")
    print(f"Mean: {sum(times) / len(times):.2f} ms")
    print(f"Median: {times[len(times)//2]:.2f} ms")
    print(f"Minimum: {times[0]:.2f} ms")
    print(f"Maximum: {times[-1]:.2f} ms")

    print("\nTop 3 predictions:")
    for letter, score in predictions:
        print(f"{letter}: {score:.4f}")


if __name__ == "__main__":
    main()
