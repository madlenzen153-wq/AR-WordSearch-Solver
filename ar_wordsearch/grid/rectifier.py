
import cv2
import numpy as np


def refine_corners(gray, corners):
    """
    Refine four grid corners to sub-pixel accuracy.
    Reject invalid or out-of-image corners safely.
    """
    gray = np.ascontiguousarray(gray)

    if gray.ndim != 2:
        raise ValueError("refine_corners expects a grayscale image.")

    height, width = gray.shape

    corners = np.asarray(
        corners, dtype=np.float32
    ).reshape(-1, 1, 2).copy()

    if corners.shape != (4, 1, 2):
        raise ValueError("Exactly four corners are required.")

    if not np.all(np.isfinite(corners)):
        raise ValueError("Corner coordinates contain invalid values.")

    # cornerSubPix uses a (5, 5) search window.
    margin = 6

    points = corners.reshape(4, 2)

    valid = (
        (points[:, 0] >= margin) &
        (points[:, 0] < width - margin) &
        (points[:, 1] >= margin) &
        (points[:, 1] < height - margin)
    )

    if not np.all(valid):
        raise ValueError(
            "Tracked corner is outside the safe image region."
        )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    try:
        refined = cv2.cornerSubPix(
            gray,
            corners,
            (5, 5),
            (-1, -1),
            criteria
        )
    except cv2.error as exc:
        raise ValueError(
            f"Corner refinement failed: {exc}"
        ) from exc

    refined = refined.reshape(4, 2)

    if not np.all(np.isfinite(refined)):
        raise ValueError("Refined corners contain invalid values.")

    return refined


def rectify_grid(image, corners, output_size=800):
    """
    Apply perspective transformation to obtain a top-down
    square view of the detected grid.

    Returns:
        warped: rectified grayscale image
        H: perspective transformation matrix
        H_inv: inverse transformation matrix
        refined_corners: refined source corners
    """
    if image is None:
        raise ValueError("Input image cannot be None")

    if output_size < 2:
        raise ValueError("output_size must be >= 2")

    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if len(image.shape) == 3
        else image.copy()
    )

    refined_corners = refine_corners(gray, corners)

    destination = np.array([
        [0, 0],
        [output_size - 1, 0],
        [output_size - 1, output_size - 1],
        [0, output_size - 1]
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(
        refined_corners.astype(np.float32),
        destination
    )

    if not np.all(np.isfinite(H)):
        raise ValueError("Invalid perspective transformation.")

    if abs(np.linalg.det(H)) < 1e-10:
        raise ValueError("Perspective transformation is singular.")

    H_inv = np.linalg.inv(H)

    warped = cv2.warpPerspective(
        gray,
        H,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC
    )

    return warped, H, H_inv, refined_corners
