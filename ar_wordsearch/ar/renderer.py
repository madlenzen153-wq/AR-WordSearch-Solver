
import cv2
import numpy as np


DIRECTION_DELTAS = {
    "RIGHT": (0, 1),
    "LEFT": (0, -1),
    "DOWN": (1, 0),
    "UP": (-1, 0),
    "DOWN_RIGHT": (1, 1),
    "DOWN_LEFT": (1, -1),
    "UP_RIGHT": (-1, 1),
    "UP_LEFT": (-1, -1),
}


def _get_match_cells(match):
    """Extract cell coordinates from SearchMatch or WordMatch."""
    cells = getattr(match, "cells", None)

    if cells:
        return [(int(r), int(c)) for r, c in cells]

    # Fallback for match objects that contain start and direction.
    start = getattr(match, "start", None)
    direction = getattr(match, "direction", None)
    word = getattr(match, "word", "")

    if start is None or direction is None:
        return []

    if isinstance(direction, str):
        delta = DIRECTION_DELTAS.get(direction.upper())
    else:
        delta = tuple(direction)

    if delta is None:
        return []

    dr, dc = delta
    return [
        (int(start[0]) + i * dr, int(start[1]) + i * dc)
        for i in range(len(word))
    ]


def _cell_center(row, col, rows, cols, width, height):
    """Return the center of a grid cell in warped-image coordinates."""
    cell_w = width / cols
    cell_h = height / rows

    return np.array(
        [
            (col + 0.5) * cell_w,
            (row + 0.5) * cell_h,
        ],
        dtype=np.float32,
    )


def draw_matches(
    image,
    matches,
    rows,
    cols,
    color=(0, 255, 0),
    thickness=3,
    show_labels=True,
):
    """
    Draw detected words on a rectified grid image.

    matches can contain SearchMatch or WordMatch objects.
    """
    output = image.copy()
    height, width = output.shape[:2]

    for match in matches:
        cells = _get_match_cells(match)

        if not cells:
            continue

        valid_cells = [
            (r, c)
            for r, c in cells
            if 0 <= r < rows and 0 <= c < cols
        ]

        if not valid_cells:
            continue

        points = np.array(
            [
                _cell_center(r, c, rows, cols, width, height)
                for r, c in valid_cells
            ],
            dtype=np.float32,
        )

        start_point = tuple(np.round(points[0]).astype(int))
        end_point = tuple(np.round(points[-1]).astype(int))

        # Draw a line through the centers of the matched cells.
        cv2.line(
            output,
            start_point,
            end_point,
            color,
            thickness,
            cv2.LINE_AA,
        )

        # Highlight each matched cell.
        radius = max(3, int(min(width / cols, height / rows) * 0.12))

        for point in points:
            center = tuple(np.round(point).astype(int))
            cv2.circle(
                output,
                center,
                radius,
                color,
                -1,
                cv2.LINE_AA,
            )

        if show_labels:
            word = getattr(match, "word", "")
            cv2.putText(
                output,
                word,
                start_point,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    return output


def draw_matches_on_original(
    original_image,
    matches,
    rows,
    cols,
    inverse_homography,
    warped_size=(800, 800),
    color=(0, 255, 0),
    thickness=4,
    show_labels=True,
    corrections=None,
):
    """
    Project detected word positions from the rectified grid
    back onto the original camera/video frame.

    inverse_homography maps warped coordinates to original coordinates.
    """
    output = original_image.copy()

    if inverse_homography is None:
        return output

    warped_width, warped_height = warped_size

    for match in matches:
        cells = _get_match_cells(match)

        if not cells:
            continue

        valid_cells = [
            (r, c)
            for r, c in cells
            if 0 <= r < rows and 0 <= c < cols
        ]

        if not valid_cells:
            continue

        warped_points = np.array(
            [
                _cell_center(
                    r,
                    c,
                    rows,
                    cols,
                    warped_width,
                    warped_height,
                )
                for r, c in valid_cells
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)

        original_points = cv2.perspectiveTransform(
            warped_points,
            np.asarray(inverse_homography, dtype=np.float32),
        ).reshape(-1, 2)

        points = np.round(original_points).astype(int)

        if len(points) >= 2:
            cv2.line(
                output,
                tuple(points[0]),
                tuple(points[-1]),
                color,
                thickness,
                cv2.LINE_AA,
            )

        radius = max(5, thickness * 2)

        for point in points:
            cv2.circle(
                output,
                tuple(point),
                radius,
                color,
                -1,
                cv2.LINE_AA,
            )

        if show_labels:
            word = getattr(match, "word", "")
            if word:
                cv2.putText(
                    output,
                    word,
                    tuple(points[0]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            # Highlight OCR-corrected cells on the original image.
            if corrections and inverse_homography is not None:
                for correction in corrections:
                    row = correction["row"]
                    col = correction["col"]

                    warped_point = _cell_center(
                        row,
                        col,
                        rows,
                        cols,
                        warped_width,
                        warped_height,
                    ).reshape(1, 1, 2)

                    original_point = cv2.perspectiveTransform(
                        warped_point,
                        np.asarray(inverse_homography, dtype=np.float32),
                    ).reshape(2)
                    center = tuple(np.round(original_point).astype(int))
                    cv2.circle(
                        output,
                        center,
                        12,
                        (0, 255, 255),
                        3,
                        cv2.LINE_AA,
                    )
                    label = f"{correction['from']} -> {correction['to']}"
                    cv2.putText(
                        output,
                        label,
                        (center[0] + 12, center[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

    return output
