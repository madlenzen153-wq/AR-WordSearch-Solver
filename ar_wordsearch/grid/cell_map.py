
import cv2
import numpy as np


def build_cell_map(image_shape, rows, cols):
    """
    Build cell centers and 8-direction neighbors.

    Coordinates use (x, y).
    Cell indices use (row, col).
    """
    height, width = image_shape[:2]

    if rows <= 0 or cols <= 0:
        raise ValueError("Rows and columns must be positive")

    cell_h = height / rows
    cell_w = width / cols

    centers = np.zeros((rows, cols, 2), dtype=np.float32)
    neighbors = {}

    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    for r in range(rows):
        for c in range(cols):
            x = (c + 0.5) * cell_w
            y = (r + 0.5) * cell_h

            centers[r, c] = [x, y]

            current_neighbors = []

            for dr, dc in directions:
                nr = r + dr
                nc = c + dc

                if 0 <= nr < rows and 0 <= nc < cols:
                    current_neighbors.append((nr, nc))

            neighbors[(r, c)] = current_neighbors

    return centers, neighbors


def get_cell_bounds(image_shape, row, col, rows, cols):
    """
    Return cell boundaries as:
    x1, y1, x2, y2
    """
    height, width = image_shape[:2]

    if not (0 <= row < rows and 0 <= col < cols):
        raise IndexError("Cell index out of range")

    x1 = round(col * width / cols)
    x2 = round((col + 1) * width / cols)

    y1 = round(row * height / rows)
    y2 = round((row + 1) * height / rows)

    return x1, y1, x2, y2


def extract_cell(image, row, col, rows, cols):
    """
    Extract one cell image using its row and column.
    """
    x1, y1, x2, y2 = get_cell_bounds(
        image.shape, row, col, rows, cols
    )

    return image[y1:y2, x1:x2].copy()


def draw_cell_map(image, centers, rows, cols):
    """
    Draw cell centers and grid boundaries for visualization.
    """
    output = image.copy()
    height, width = image.shape[:2]

    # Draw horizontal boundaries
    for r in range(rows + 1):
        y = round(r * height / rows)
        cv2.line(output, (0, y), (width - 1, y), (0, 180, 0), 1)

    # Draw vertical boundaries
    for c in range(cols + 1):
        x = round(c * width / cols)
        cv2.line(output, (x, 0), (x, height - 1), (0, 180, 0), 1)

    # Draw cell centers
    for r in range(rows):
        for c in range(cols):
            x, y = centers[r, c].astype(int)

            cv2.circle(
                output,
                (x, y),
                3,
                (0, 0, 255),
                -1
            )

    return output
