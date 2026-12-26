
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.search.engine import search_words


# مسارات الملفات
GRID_PATH = PROJECT_ROOT / "results" / "ocr" / "recognized_grid.txt"
WORDS_PATH = PROJECT_ROOT / "data" / "words.txt"
OUTPUT_PATH = PROJECT_ROOT / "results" / "ocr" / "word_search_results.txt"


def load_grid(file_path):
    """قراءة شبكة OCR من الملف."""

    grid = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            # يدعم الحروف المفصولة بمسافات
            # ويدعم الحروف المكتوبة متصلة
            if " " in line:
                row = line.split()
            else:
                row = list(line)

            grid.append(row)

    return grid


def main():
    if not GRID_PATH.exists():
        raise FileNotFoundError(f"Grid not found: {GRID_PATH}")

    if not WORDS_PATH.exists():
        raise FileNotFoundError(f"Words file not found: {WORDS_PATH}")

    grid = load_grid(GRID_PATH)

    with open(WORDS_PATH, "r", encoding="utf-8") as file:
        words = [
            line.strip().upper()
            for line in file
            if line.strip()
        ]

    print("Grid dimensions:", len(grid), "x", len(grid[0]))
    print("Words to search:", len(words))

    found, not_found = search_words(grid, words)

    print("\n========== FOUND WORDS ==========")

    for match in found:
        print(
            f"{match.word}: "
            f"Start={match.start}, "
            f"End={match.end}, "
            f"Direction={match.direction}"
        )

    print("\n========== NOT FOUND ==========")

    for word in not_found:
        print(word)

    # حفظ النتائج
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        file.write("FOUND WORDS\n")

        for match in found:
            file.write(
                f"{match.word}: "
                f"Start={match.start}, "
                f"End={match.end}, "
                f"Direction={match.direction}\n"
            )

        file.write("\nNOT FOUND\n")

        for word in not_found:
            file.write(word + "\n")

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
