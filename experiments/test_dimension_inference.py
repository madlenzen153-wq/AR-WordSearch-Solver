
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.grid.dimension import infer_grid_dimensions
from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.ocr.reader import prepare_template_bank
from ar_wordsearch.search.engine import load_words


# Input files
IMAGE_PATH = PROJECT_ROOT / "results" / "rectification" / "rectified_grid.png"
WORDS_PATH = PROJECT_ROOT / "data" / "words.txt"

# Load rectified image
warped = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)

if warped is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Load words
words = load_words(WORDS_PATH)

# Generate templates once
print("Generating templates...")
templates = generate_templates()

print("Preparing template bank...")
prepared_templates = prepare_template_bank(templates)

# Infer dimensions
print("\nTesting dimensions from 8x8 to 16x16...\n")

best, results = infer_grid_dimensions(
    warped=warped,
    templates=templates,
    words=words,
    prepared_templates=prepared_templates
)

# Display results
print("\n========== BEST RESULT ==========")
print(f"Detected dimensions: {best['size']}x{best['size']}")
print(f"Mean OCR confidence: {best['mean_confidence']:.4f}")
print(f"Words found: {len(best['found'])}/{len(words)}")
print(f"Failed cells: {best['failed_cells']}")

print("\nRecognized grid:")

for row in best["grid"]:
    print(" ".join(row))

print("\nFound words:")

for match in best["found"]:
    print(match.word)

print("\nNot found:")

for word in best["not_found"]:
    print(word)
