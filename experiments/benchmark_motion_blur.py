
import sys
from pathlib import Path
import cv2
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.preproc.filters import (
    apply_motion_blur,
    apply_filter,
    calculate_psnr,
    calculate_blur_score,
)

IMAGE_PATH = PROJECT_ROOT / "data" / "example_1.png"
OUTPUT_DIR = PROJECT_ROOT / "results" / "motion_blur"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

results = []

# Test different motion blur strengths
for kernel_size in [5, 11, 21]:
    blurred = apply_motion_blur(image, kernel_size)

    # Try Gaussian after motion blur
    restored = apply_filter(
        blurred,
        method="gaussian",
        ksize=3
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"motion_{kernel_size}.png"),
        blurred
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"gaussian_{kernel_size}.png"),
        restored
    )

    results.append({
        "kernel_size": kernel_size,
        "blurred_psnr": calculate_psnr(image, blurred),
        "restored_psnr": calculate_psnr(image, restored),
        "blurred_score": calculate_blur_score(blurred),
        "restored_score": calculate_blur_score(restored),
    })

    print(f"\nKernel size: {kernel_size}")
    print(
        f"Motion PSNR: {results[-1]['blurred_psnr']:.2f} dB"
    )
    print(
        f"After Gaussian PSNR: {results[-1]['restored_psnr']:.2f} dB"
    )
    print(
        f"Motion blur score: {results[-1]['blurred_score']:.2f}"
    )
    print(
        f"After Gaussian score: {results[-1]['restored_score']:.2f}"
    )

csv_path = OUTPUT_DIR / "motion_blur_results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nAll results saved to:", OUTPUT_DIR)
