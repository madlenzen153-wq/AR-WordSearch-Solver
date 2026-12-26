
import sys
import time
from pathlib import Path

import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import (
    match_glyph,
    prepare_template_bank
)

# Load templates and one previously saved glyph
print("Generating templates...")
templates = generate_templates()

glyph_path = PROJECT_ROOT / "results" / "ocr" / "cell_4_7.png"
glyph = cv2.imread(str(glyph_path), cv2.IMREAD_GRAYSCALE)

if glyph is None:
    raise FileNotFoundError(glyph_path)

print("Preparing optimized template bank...")
bank = prepare_template_bank(templates)

# Compare predictions
old_result = match_glyph(glyph, templates, top_k=3)

new_result = match_glyph(
    glyph,
    templates,
    top_k=3,
    prepared_templates=bank
)

print("\n========== ACCURACY COMPARISON ==========")

print("Old method:")
for letter, score in old_result:
    print(f"{letter}: {score:.6f}")

print("\nOptimized method:")
for letter, score in new_result:
    print(f"{letter}: {score:.6f}")

print("\nSame ranking:", 
      [x[0] for x in old_result] == [x[0] for x in new_result])

print("\n========== SPEED BENCHMARK ==========")

iterations = 30

# Warm-up
for _ in range(5):
    match_glyph(glyph, templates)

for _ in range(5):
    match_glyph(
        glyph,
        templates,
        prepared_templates=bank
    )

old_times = []
new_times = []

for _ in range(iterations):
    start = time.perf_counter()
    match_glyph(glyph, templates)
    old_times.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    match_glyph(
        glyph,
        templates,
        prepared_templates=bank
    )
    new_times.append((time.perf_counter() - start) * 1000)

print(f"\nIterations: {iterations}")

print(
    f"Old median: "
    f"{np.median(old_times):.2f} ms"
)

print(
    f"New median: "
    f"{np.median(new_times):.2f} ms"
)

speedup = np.median(old_times) / np.median(new_times)

print(f"Speedup: {speedup:.2f}x")
