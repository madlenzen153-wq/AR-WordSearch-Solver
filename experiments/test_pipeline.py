
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.pipeline import WordSearchPipeline


IMAGE_PATH = PROJECT_ROOT / "data" / "example_1.png"
WORDS_PATH = PROJECT_ROOT / "data" / "words.txt"

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

pipeline = WordSearchPipeline(WORDS_PATH)

result = pipeline.process_image(image)

if not result["success"]:
    print("Pipeline failed:", result["reason"])
    raise SystemExit(1)

print("\n========== PIPELINE RESULT ==========")
print("Dimensions:", result["dimensions"], "x", result["dimensions"])
print("Confidence:", round(result["confidence"], 4))
print("Found:", len(result["found"]))
print("Not found:", len(result["not_found"]))

print("\nRecognized grid:")
for row in result["grid"]:
    print(" ".join(row))

print("\nFound words:")
for match in result["found"]:
    print(match.word)

print("\nNot found:")
for word in result["not_found"]:
    print(word)
