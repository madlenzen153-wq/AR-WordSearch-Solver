
import cv2
import numpy as np


class LKTracker:
    """Track grid corners using Lucas-Kanade optical flow and RANSAC."""

    def __init__(
        self,
        max_corners=250,
        quality_level=0.01,
        min_distance=7,
        min_points=8,
        min_inliers=6,
    ):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.min_points = min_points
        self.min_inliers = min_inliers

        self.previous_gray = None
        self.previous_points = None
        self.corners = None

    def initialize(self, gray, corners):
        """Initialize tracking from a grayscale frame and 4 grid corners."""
        if gray.ndim != 2:
            raise ValueError("LKTracker expects a grayscale image.")

        corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        mask = np.zeros(gray.shape, dtype=np.uint8)
        polygon = np.round(corners).astype(np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=7,
        )

        if points is None or len(points) < self.min_points:
            self.reset()
            return False

        self.previous_gray = gray.copy()
        self.previous_points = points
        self.corners = corners.copy()
        return True

    def update(self, gray):
        """Track the grid and return updated corners plus tracking metrics."""
        if self.previous_gray is None or self.previous_points is None:
            return {"success": False, "reason": "Tracker not initialized"}

        if gray.ndim != 2:
            raise ValueError("LKTracker expects a grayscale image.")

        next_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            self.previous_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )

        if next_points is None or status is None:
            return {"success": False, "reason": "Optical flow failed"}

        valid = status.reshape(-1) == 1
        old_good = self.previous_points.reshape(-1, 2)[valid]
        new_good = next_points.reshape(-1, 2)[valid]

        tracked_count = len(new_good)
        tracking_ratio = tracked_count / max(len(self.previous_points), 1)

        if tracked_count < self.min_points:
            return {
                "success": False,
                "reason": "Not enough tracked points",
                "tracked_points": tracked_count,
                "tracking_ratio": tracking_ratio,
            }

        homography, inlier_mask = cv2.findHomography(
            old_good,
            new_good,
            cv2.RANSAC,
            3.0,
        )

        if homography is None or inlier_mask is None:
            return {
                "success": False,
                "reason": "RANSAC failed",
                "tracked_points": tracked_count,
                "tracking_ratio": tracking_ratio,
            }

        inliers = inlier_mask.reshape(-1).astype(bool)
        inlier_count = int(np.sum(inliers))
        inlier_ratio = inlier_count / max(tracked_count, 1)

        if inlier_count < self.min_inliers:
            return {
                "success": False,
                "reason": "Not enough RANSAC inliers",
                "tracked_points": tracked_count,
                "inliers": inlier_count,
                "inlier_ratio": inlier_ratio,
                "tracking_ratio": tracking_ratio,
            }

        new_corners = cv2.perspectiveTransform(
            self.corners.reshape(1, 4, 2),
            homography,
        ).reshape(4, 2)

        if not np.all(np.isfinite(new_corners)):
            return {"success": False, "reason": "Invalid tracked corners"}

        # Keep only RANSAC inliers for the next tracking step.
        self.previous_gray = gray.copy()
        self.previous_points = new_good[inliers].reshape(-1, 1, 2)
        self.corners = new_corners.astype(np.float32)

        return {
            "success": True,
            "corners": self.corners.copy(),
            "tracked_points": tracked_count,
            "inliers": inlier_count,
            "inlier_ratio": inlier_ratio,
            "tracking_ratio": tracking_ratio,
        }

    def reset(self):
        self.previous_gray = None
        self.previous_points = None
        self.corners = None
