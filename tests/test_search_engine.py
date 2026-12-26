
from ar_wordsearch.search.engine import search_word, search_words


GRID = [
    list("CAMERA"),
    list("PIXELB"),
    list("KERNEL"),
    list("FILTER"),
    list("VISION"),
    list("ROBOTX"),
]


def test_horizontal_right():
    result = search_word(GRID, "CAMERA")

    assert result is not None
    assert result.start == (0, 0)
    assert result.end == (0, 5)
    assert result.direction == "RIGHT"


def test_horizontal_left():
    result = search_word(GRID, "LEXIP")

    assert result is not None
    assert result.direction == "LEFT"


def test_vertical():
    result = search_word(GRID, "CPKFV")

    assert result is not None
    assert result.direction == "DOWN"


def test_not_found():
    result = search_word(GRID, "PYTHON")

    assert result is None


def test_search_multiple_words():
    found, not_found = search_words(
        GRID,
        ["CAMERA", "ROBOT", "PYTHON"]
    )

    assert len(found) == 2
    assert not_found == ["PYTHON"]


import pytest


@pytest.mark.parametrize(
    "word, start, direction, expected_direction",
    [
        ("CAT", (0, 0), (1, 1), "DOWN_RIGHT"),
        ("DOG", (0, 4), (1, -1), "DOWN_LEFT"),
        ("SUN", (4, 0), (-1, 1), "UP_RIGHT"),
        ("MAP", (4, 4), (-1, -1), "UP_LEFT"),
    ],
)
def test_diagonal_directions(
    word, start, direction, expected_direction
):
    # إنشاء شبكة فارغة 5x5
    grid = [["X" for _ in range(5)] for _ in range(5)]

    r, c = start
    dr, dc = direction

    # وضع حروف الكلمة على القطر المطلوب
    for letter in word:
        grid[r][c] = letter
        r += dr
        c += dc

    result = search_word(grid, word)

    assert result is not None
    assert result.direction == expected_direction
    assert result.start == start
