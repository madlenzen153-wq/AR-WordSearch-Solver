
import cv2
import numpy as np


def order_corners(points):
    """
    Arrange four points in this order:
    top-left, top-right, bottom-right, bottom-left.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]       # Top-left
    ordered[2] = points[np.argmax(sums)]       # Bottom-right
    ordered[1] = points[np.argmin(differences)]  # Top-right
    ordered[3] = points[np.argmax(differences)]  # Bottom-left

    return ordered


def get_contours(binary_image):
    """
    Extract external contours from a binary image.
    """
    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_EXTERNAL,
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
