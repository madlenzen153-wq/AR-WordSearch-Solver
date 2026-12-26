
import cv2
import numpy as np


def order_corners(points):
    """
    Order four points clockwise (on screen), starting near the top-left.
    Sorting by angle around the centroid stays valid at any rotation.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def get_contours(binary_image):
    """
    Extract all contours (the grid frame lies inside the paper edge) from a binary image.
    """
    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours


def get_quad_candidates(binary_image, min_area=1000):
    """
    Find convex quadrilateral candidates.

    Returns:
        List of dictionaries containing:
        - corners
        - area
        - perimeter
    """
    contours = get_contours(binary_image)
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        perimeter = cv2.arcLength(contour, True)

        approximation = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approximation) != 4:
            continue

        if not cv2.isContourConvex(approximation):
            continue

        corners = order_corners(approximation.reshape(4, 2))

        candidates.append({
            "corners": corners,
            "area": float(area),
            "perimeter": float(perimeter),
        })

    candidates.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    return candidates
