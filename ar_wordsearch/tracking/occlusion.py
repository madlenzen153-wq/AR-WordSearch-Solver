
import cv2


def calculate_blur_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def assess_occlusion(
    tracking_result,
    blur_score,
    min_tracking_ratio=0.35,
    min_inlier_ratio=0.50,
    min_blur_score=25.0,
):
    if not tracking_result.get("success", False):
        return True, tracking_result.get("reason", "Tracking failed")

    if tracking_result.get("tracking_ratio", 0) < min_tracking_ratio:
        return True, "Too few tracked points"

    if tracking_result.get("inlier_ratio", 0) < min_inlier_ratio:
        return True, "Low RANSAC inlier ratio"

    if blur_score < min_blur_score:
        return True, "Frame is too blurry"

    return False, "Tracking reliable"
