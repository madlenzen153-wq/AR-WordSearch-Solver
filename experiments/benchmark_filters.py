
import csv
import time
from pathlib import Path

import cv2
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from ar_wordsearch.preproc.filters import (
    benchmark_filter,
    apply_otsu,
    apply_adaptive,
)

IMAGE_PATH = PROJECT_ROOT / "data" / "example_1.png"
OUTPUT_DIR = PROJECT_ROOT / "results" / "filter_benchmark"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

results = []

for method in ["gaussian", "median", "bilateral"]:
    result = benchmark_filter(gray, method)

    filtered = result["result"]
    cv2.imwrite(
        str(OUTPUT_DIR / f"{method}.png"),
        filtered
    )

    results.append({
        "method": method,
        "time_ms": result["time_ms"],
        "psnr_db": result["psnr"],
    })

    print(
        f"{method:10s} | "
        f"Time: {result['time_ms']:.3f} ms | "
        f"PSNR: {result['psnr']:.2f} dB"
    )

# Compare thresholding methods
otsu_start = time.perf_counter()
_, otsu = apply_otsu(gray)
otsu_time = (time.perf_counter() - otsu_start) * 1000

adaptive_start = time.perf_counter()
adaptive = apply_adaptive(gray)
adaptive_time = (time.perf_counter() - adaptive_start) * 1000

cv2.imwrite(str(OUTPUT_DIR / "otsu.png"), otsu)
cv2.imwrite(str(OUTPUT_DIR / "adaptive.png"), adaptive)

print(f"\nOtsu time: {otsu_time:.3f} ms")
print(f"Adaptive time: {adaptive_time:.3f} ms")

with open(
    OUTPUT_DIR / "filter_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["method", "time_ms", "psnr_db"]
    )
    writer.writeheader()
    writer.writerows(results)

print("\nResults saved to:", OUTPUT_DIR)
