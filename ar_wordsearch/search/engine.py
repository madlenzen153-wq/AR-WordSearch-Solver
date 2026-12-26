
from dataclasses import dataclass
from typing import Optional


# الاتجاهات الثمانية: (تغير الصف، تغير العمود)
DIRECTIONS = {
    "RIGHT": (0, 1),
    "LEFT": (0, -1),
    "DOWN": (1, 0),
    "UP": (-1, 0),
    "DOWN_RIGHT": (1, 1),
    "DOWN_LEFT": (1, -1),
    "UP_RIGHT": (-1, 1),
    "UP_LEFT": (-1, -1),
}


@dataclass
class SearchMatch:
    word: str
    start: tuple[int, int]
    end: tuple[int, int]
    direction: str
    cells: list[tuple[int, int]]


def normalize_grid(grid):
    """تحويل جميع الحروف إلى أحرف إنجليزية كبيرة."""
    return [
        [str(letter).strip().upper() for letter in row]
        for row in grid
    ]


def search_word(grid, word) -> Optional[SearchMatch]:
    """
    البحث عن كلمة في شبكة الحروف في الاتجاهات الثمانية.
    يعيد أول تطابق، أو None إذا لم يجد الكلمة.
    """
    grid = normalize_grid(grid)
    word = word.strip().upper()

    if not grid or not grid[0] or not word:
        return None

    rows = len(grid)
    cols = len(grid[0])

    if any(len(row) != cols for row in grid):
        raise ValueError("Grid must be rectangular.")

    word_length = len(word)

    for r in range(rows):
        for c in range(cols):

            # لا نبدأ البحث إلا من خلية تطابق أول حرف
            if grid[r][c] != word[0]:
                continue

            for direction_name, (dr, dc) in DIRECTIONS.items():

                end_r = r + (word_length - 1) * dr
                end_c = c + (word_length - 1) * dc

                # التأكد من أن نهاية الكلمة داخل الشبكة
                if not (0 <= end_r < rows and 0 <= end_c < cols):
                    continue

                cells = []
                matched = True

                for i in range(word_length):
                    current_r = r + i * dr
                    current_c = c + i * dc

                    if grid[current_r][current_c] != word[i]:
                        matched = False
                        break

                    cells.append((current_r, current_c))

                if matched:
                    return SearchMatch(
                        word=word,
                        start=(r, c),
                        end=(end_r, end_c),
                        direction=direction_name,
                        cells=cells,
                    )

    return None


def search_words(grid, words):
    """
    البحث عن جميع الكلمات.
    يفصل الكلمات الموجودة عن الكلمات غير الموجودة.
    """
    found = []
    not_found = []

    for word in words:
        word = word.strip().upper()

        if not word:
            continue

        match = search_word(grid, word)

        if match is not None:
            found.append(match)
        else:
            not_found.append(word)

    return found, not_found


def load_words(file_path):
    """قراءة الكلمات، بحيث تكون كل كلمة في سطر."""
    with open(file_path, "r", encoding="utf-8") as file:
        return [
            line.strip().upper()
            for line in file
            if line.strip()
        ]
