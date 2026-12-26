
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.ocr.templates import generate_templates

templates = generate_templates()

print("Number of letters:", len(templates))

for letter in ["A", "O", "D", "R"]:
    print(f"{letter}: {len(templates[letter])} templates")

total = sum(len(items) for items in templates.values())

print("Total templates:", total)

assert len(templates) == 26
assert all(len(items) == 48 for items in templates.values())
assert total == 1248

print("Template verification passed!")
