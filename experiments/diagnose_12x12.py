import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.search.engine import search_word


IMAGE_PATH = PROJECT_ROOT / "test_images_12x12" / "puzzle_12x12.png"
WORDS_PATH = PROJECT_ROOT / "test_images_12x12" / "words_12x12.txt"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Could not read: {IMAGE_PATH}")

pipeline = WordSearchPipeline(str(WORDS_PATH))
result = pipeline.process_image(image)

if not result["success"]:
    print("Pipeline failed:", result["reason"])
    raise SystemExit(1)

print("\n========== DETECTED GRID ==========")
print("Detected dimensions:", result["dimensions"])

for row in result["grid"]:
    print(" ".join(row))

print("\n========== WORD RESULTS ==========")
print("Found:", result["found"])
print("Not found:", result["not_found"])

print("\n========== DIRECT CODE SEARCH ==========")
code_match = search_word(result["grid"], "CODE")
print(code_match)