import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.ocr.reader import recognize_cell


IMAGE_PATH = PROJECT_ROOT / "test_images_12x12" / "puzzle_12x12.png"
WORDS_PATH = PROJECT_ROOT / "test_images_12x12" / "words_12x12.txt"

OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr" / "diagnose_code"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# The cell containing the original D in CODE.
TARGET_ROW = 5
TARGET_COL = 11

print("Loading image...")
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

print("Initializing pipeline...")
pipeline = WordSearchPipeline(str(WORDS_PATH))

print("Processing image...")
result = pipeline.process_image(image)

if not result["success"]:
    raise RuntimeError(result["reason"])

warped = result["warped"]
size = result["dimensions"]

print(f"\nDetected grid: {size}x{size}")

if size != 12:
    raise RuntimeError(
        f"Expected 12x12, but detected {size}x{size}"
    )

height, width = warped.shape[:2]

y1 = round(TARGET_ROW * height / size)
y2 = round((TARGET_ROW + 1) * height / size)

x1 = round(TARGET_COL * width / size)
x2 = round((TARGET_COL + 1) * width / size)

cell = warped[y1:y2, x1:x2]

predictions, glyph = recognize_cell(
    cell,
    pipeline.templates,
    top_k=5,
    prepared_templates=pipeline.prepared_templates
)

print("\n========== TARGET CELL ==========")
print(f"Row: {TARGET_ROW}, Column: {TARGET_COL}")
print("Original expected letter: D")


print("\nTop 5 OCR predictions:")
for letter, score in predictions:
    print(f"{letter}: {score:.5f}")

# Inspect the best individual templates for O and D.
matrix = pipeline.prepared_templates["centered_templates"]
template_norms = pipeline.prepared_templates["template_norms"]
offsets = pipeline.prepared_templates["offsets"]
letters = pipeline.prepared_templates["letters"]

glyph_vector = glyph.astype("float32").reshape(-1)
centered_glyph = glyph_vector - glyph_vector.mean()
glyph_norm = __import__("numpy").linalg.norm(centered_glyph)

scores = (
    matrix @ centered_glyph
) / (template_norms * glyph_norm)

font_names = ["simplex", "duplex", "complex", "triplex"]
scales = [1.5, 1.8, 2.1, 2.4]
thicknesses = [1, 2, 3]

print("\n========== BEST TEMPLATE DETAILS ==========")

for target_letter in ["O", "D"]:
    letter_index = letters.index(target_letter)
    start, end = offsets[letter_index]

    local_scores = scores[start:end]
    best_local_index = int(local_scores.argmax())
    best_score = float(local_scores[best_local_index])

    font_index = best_local_index // 12
    scale_index = (best_local_index % 12) // 3
    thickness_index = best_local_index % 3

    template = matrix[start + best_local_index].reshape(32, 32)

    print(f"\nLetter: {target_letter}")
    print(f"Best score: {best_score:.5f}")
    print(f"Font: {font_names[font_index]}")
    print(f"Scale: {scales[scale_index]}")
    print(f"Thickness: {thicknesses[thickness_index]}")

    template_path = OUTPUT_DIR / f"best_template_{target_letter}.png"
    cv2.imwrite(
        str(template_path),
        pipeline.templates[target_letter][best_local_index]
    )

    print(f"Saved: {template_path}")

cell_path = OUTPUT_DIR / "code_target_cell.png"
glyph_path = OUTPUT_DIR / "code_target_glyph.png"

cv2.imwrite(str(cell_path), cell)
cv2.imwrite(str(glyph_path), glyph)

print("\nSaved diagnostic images:")
print(cell_path)
print(glyph_path)
