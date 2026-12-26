import random
from pathlib import Path

import cv2
import numpy as np


random.seed(42)

SIZE = 12
WORDS = [
    "PYTHON",
    "MATRIX",
    "PIXEL",
    "DEBUG",
    "LOGIC",
    "ARRAY",
    "CODE",
    "TRACK",
]

grid = [["" for _ in range(SIZE)] for _ in range(SIZE)]

directions = [
    (0, 1), (1, 0), (1, 1), (-1, 1),
    (0, -1), (-1, 0), (-1, -1), (1, -1)
]


def get_positions(word):
    positions = []

    for dr, dc in directions:
        for r in range(SIZE):
            for c in range(SIZE):
                end_r = r + (len(word) - 1) * dr
                end_c = c + (len(word) - 1) * dc

                if not (0 <= end_r < SIZE and 0 <= end_c < SIZE):
                    continue

                cells = [
                    (r + i * dr, c + i * dc)
                    for i in range(len(word))
                ]

                if all(
                    grid[rr][cc] in ("", letter)
                    for (rr, cc), letter in zip(cells, word)
                ):
                    positions.append(cells)

    random.shuffle(positions)
    return positions


def place_all_words(index=0):
    ordered_words = sorted(WORDS, key=len, reverse=True)

    if index == len(ordered_words):
        return True

    word = ordered_words[index]

    for cells in get_positions(word):
        previous = [
            grid[r][c] for r, c in cells
        ]

        for (r, c), letter in zip(cells, word):
            grid[r][c] = letter

        if place_all_words(index + 1):
            return True

        # Backtrack: restore previous grid state.
        for (r, c), old_value in zip(cells, previous):
            grid[r][c] = old_value

    return False


if not place_all_words():
    raise RuntimeError("Could not generate a valid puzzle.")


if not place_all_words():
    raise RuntimeError("Could not generate a valid puzzle.")

for r in range(SIZE):
    for c in range(SIZE):
        if not grid[r][c]:
            grid[r][c] = random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# Draw the puzzle.
cell = 90
margin = 80
board_size = SIZE * cell
image_size = board_size + 2 * margin

image = np.full((image_size, image_size, 3), 255, dtype=np.uint8)

x0 = margin
y0 = margin

cv2.rectangle(
    image,
    (x0, y0),
    (x0 + board_size, y0 + board_size),
    (0, 0, 0),
    4
)

for i in range(1, SIZE):
    x = x0 + i * cell
    y = y0 + i * cell

    cv2.line(image, (x, y0), (x, y0 + board_size), (210, 210, 210), 1)
    cv2.line(image, (x0, y), (x0 + board_size, y), (210, 210, 210), 1)

for r in range(SIZE):
    for c in range(SIZE):
        letter = grid[r][c]

        text_size = cv2.getTextSize(
            letter, cv2.FONT_HERSHEY_SIMPLEX, 1.15, 2
        )[0]

        x = x0 + c * cell + (cell - text_size[0]) // 2
        y = y0 + r * cell + (cell + text_size[1]) // 2

        cv2.putText(
            image,
            letter,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )


output_dir = Path("test_images_12x12")
output_dir.mkdir(exist_ok=True)

cv2.imwrite(str(output_dir / "puzzle_12x12.png"), image)

with open(output_dir / "words_12x12.txt", "w") as f:
    f.write("\n".join(WORDS))

print(f"Generated {SIZE}x{SIZE} puzzle successfully.")
print("\nGrid:")
for row in grid:
    print(" ".join(row))

print("\nWords:", WORDS)