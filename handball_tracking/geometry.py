"""Court geometry, bidirectional homography and bounded calibration lifetime."""

from dataclasses import dataclass
import cv2
import numpy as np
import yaml

from .config import resolve_path


def transform(points, matrix: np.ndarray) -> np.ndarray:
    """Apply a homography, rejecting points on the projective horizon."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return points
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    if not np.isfinite(homogeneous).all() or np.any(abs(homogeneous[:, 2]) < 1e-8):
        raise ValueError("Projection meets the horizon or contains non-finite values")
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


@dataclass(frozen=True)
class Court:
    """Metric court: x runs left to right, y runs far to near touchline."""

    length: float = 40.0
    width: float = 20.0
    goal_width: float = 3.0

    @property
    def corners(self) -> np.ndarray:
        """Return the four court corners in perimeter order."""
        return np.array([[0, 0], [self.length, 0], [self.length, self.width], [0, self.width]], dtype=float)

    def contains(self, point, margin: float = 0.0) -> bool:
        """Check finite metric coordinates, optionally allowing a small margin."""
        x, y = point
        return bool(np.isfinite([x, y]).all() and -margin <= x <= self.length + margin
                    and -margin <= y <= self.width + margin)

    def lines(self) -> list[tuple[np.ndarray, bool]]:
        """Return polylines and dashed flags using 6 m and 9 m goal-area arcs."""
        result = [(np.vstack([self.corners, self.corners[0]]), False),
                  (np.array([[self.length / 2, 0], [self.length / 2, self.width]]), False)]
        far, near = (self.width - self.goal_width) / 2, (self.width + self.goal_width) / 2
        for right in (False, True):
            for radius in (6, 9):
                angle = np.linspace(-np.pi / 2, 0, 64)
                upper = np.column_stack([radius * np.cos(angle), far + radius * np.sin(angle)])
                angle = np.linspace(0, np.pi / 2, 64)
                lower = np.column_stack([radius * np.cos(angle), near + radius * np.sin(angle)])
                curve = np.vstack([upper, lower])
                curve[:, 1] = np.clip(curve[:, 1], 0, self.width)
                # Crop 9 m arcs at the sidelines with exact circle intersections.
                if radius == 9:
                    theta = np.arcsin(min(far / radius, 1))
                    upper = np.column_stack([radius * np.cos(np.linspace(-theta, 0, 64)),
                                            far + radius * np.sin(np.linspace(-theta, 0, 64))])
                    lower = np.column_stack([radius * np.cos(np.linspace(0, theta, 64)),
                                            near + radius * np.sin(np.linspace(0, theta, 64))])
                    curve = np.vstack([upper, lower])
                if right:
                    curve[:, 0] = self.length - curve[:, 0]
                result.append((curve, radius == 9))
            for distance, half_width in ((7, 0.5), (4, 0.075)):
                x = self.length - distance if right else distance
                result.append((np.array([[x, self.width / 2 - half_width],
                                         [x, self.width / 2 + half_width]]), False))
        return result


def projected_court_is_plausible(matrix: np.ndarray, court: Court) -> bool:
    """Reject maps whose full court crosses a projective horizon or folds over."""
    homogeneous = np.column_stack([court.corners, np.ones(4)]) @ np.asarray(matrix, float).T
    if not np.isfinite(homogeneous).all():
        return False
    denominators = homogeneous[:, 2]
    scale = max(float(np.max(np.abs(denominators))), 1.0)
    if np.any(np.abs(denominators) <= 1e-8 * scale):
        return False
    if not (np.all(denominators > 0) or np.all(denominators < 0)):
        return False
    projected = homogeneous[:, :2] / denominators[:, None]
    return bool(np.isfinite(projected).all()
                and cv2.isContourConvex(projected.astype(np.float32)))


def load_landmarks(path: str, court: Court) -> tuple[np.ndarray, np.ndarray]:
    """Read the single authoritative label map, scaling to configured dimensions."""
    data = yaml.safe_load(resolve_path(path).read_text())["landmarks"]
    if sorted(data) != list(range(37)):
        raise ValueError("The local pose checkpoint requires exactly 37 landmark IDs")
    coordinates = np.array([data[i]["xy"] for i in range(37)], dtype=float)
    coordinates *= np.array([court.length / 40, court.width / 20])
    used = np.array([data[i].get("use", True) for i in range(37)], dtype=bool)
    return coordinates, used


@dataclass
class Calibration:
    """A fitted image-to-court map and its measured pixel fitting error."""

    image_to_court: np.ndarray
    court_to_image: np.ndarray
    inliers: int
    candidates: int
    rmse_pixels: float
    frame: int
    label_hypothesis: str = "original"


def estimate_calibration(image_points: np.ndarray, court_points: np.ndarray,
                         frame: int, image_shape: tuple, settings: dict,
                         court: Court | None = None) -> Calibration | None:
    """Fit court-to-image in pixel RANSAC units and reject degenerate solutions."""
    image_points, court_points = np.asarray(image_points, float), np.asarray(court_points, float)
    if len(image_points) < max(4, settings["min_inliers"]):
        return None
    if not np.isfinite(image_points).all() or not np.isfinite(court_points).all():
        return None
    for points in (image_points, court_points):
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            return None
    height, width = image_shape[:2]
    area = cv2.contourArea(cv2.convexHull(image_points.astype(np.float32)))
    if area < height * width * settings["min_image_area_fraction"]:
        return None
    matrix, mask = cv2.findHomography(court_points, image_points, cv2.RANSAC,
                                     settings["ransac_pixels"], maxIters=3000, confidence=0.995)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < settings["min_inliers"] or inliers.mean() < settings["min_inlier_ratio"]:
        return None
    if np.linalg.cond(matrix) > 1e9:
        return None
    if court is not None and not projected_court_is_plausible(matrix, court):
        return None
    try:
        inverse = np.linalg.inv(matrix)
        residuals = transform(court_points[inliers], matrix) - image_points[inliers]
    except (ValueError, np.linalg.LinAlgError):
        return None
    rmse = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
    if rmse > settings["max_rmse_pixels"]:
        return None
    # A valid local map must preserve the expected left/right and far/near order.
    midpoint = court_points[inliers].mean(axis=0)
    basis = transform([midpoint, midpoint + [1, 0], midpoint + [0, 1]], matrix)
    dx, dy = basis[1] - basis[0], basis[2] - basis[0]
    if dx[0] <= 0 or dy[1] <= 0 or np.linalg.det(np.stack([dx, dy])) <= 0:
        return None
    return Calibration(inverse, matrix, int(inliers.sum()), len(image_points), rmse, frame)


def camera_footprint(calibration: Calibration, shape: tuple, court: Court) -> np.ndarray:
    """Clip the court by image-boundary half-planes, robust even near a horizon.

    This is the intersection of the inverse-projected image with the court.
    Homogeneous clipping avoids connecting frame corners across infinity.
    """
    height, width = shape[:2]
    matrix = calibration.court_to_image.copy()
    middle = np.array([court.length / 2, court.width / 2, 1.0])
    if matrix[2] @ middle < 0:
        matrix *= -1
    planes = [matrix[2], matrix[0], (width - 1) * matrix[2] - matrix[0],
              matrix[1], (height - 1) * matrix[2] - matrix[1]]
    polygon = court.corners.copy()
    for plane in planes:
        clipped = []
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            da, db = plane @ np.r_[a, 1], plane @ np.r_[b, 1]
            if da >= 0:
                clipped.append(a)
            if (da >= 0) != (db >= 0):
                clipped.append(a + (b - a) * da / (da - db))
        polygon = np.asarray(clipped, dtype=float).reshape(-1, 2)
        if len(polygon) < 3:
            return np.empty((0, 2))
    return polygon


class Calibrator:
    """Update from pose landmarks every frame; never retain stale maps forever."""

    def __init__(self, court: Court, settings: dict):
        """Load label semantics and initialize an empty calibration state."""
        self.court, self.settings = court, settings
        self.landmarks, self.enabled = load_landmarks(settings["landmarks"], court)
        self.current: Calibration | None = None

    def reset(self) -> None:
        """Invalidate calibration after a camera cut."""
        self.current = None

    def update(self, keypoints: np.ndarray | None, index: int, shape: tuple) -> tuple[Calibration | None, str]:
        """Return a fresh map, a briefly reused map, or an explicit unavailable state."""
        candidate = None
        if keypoints is not None and keypoints.shape == (37, 3):
            valid = self.enabled & (keypoints[:, 2] >= self.settings["keypoint_confidence"])
            valid &= np.isfinite(keypoints).all(axis=1)
            valid &= (keypoints[:, 0] > 0) & (keypoints[:, 0] < shape[1])
            valid &= (keypoints[:, 1] > 0) & (keypoints[:, 1] < shape[0])
            candidate = estimate_calibration(keypoints[valid, :2], self.landmarks[valid], index,
                                             shape, self.settings, self.court)
            # Original training used identity flip_idx with horizontal augmentation.
            # Compare a reflected-label hypothesis, accepting only maps with the
            # canonical image orientation. Record which interpretation was used.
            reflected = self.landmarks[valid].copy()
            reflected[:, 0] = self.court.length - reflected[:, 0]
            alternate = estimate_calibration(keypoints[valid, :2], reflected, index,
                                             shape, self.settings, self.court)
            if alternate is not None and (candidate is None or alternate.inliers > candidate.inliers):
                alternate.label_hypothesis = "reflected_labels"
                candidate = alternate
        if candidate is not None:
            if self.current is not None:
                # Check local landmark motion, not matrix coefficients or far extrapolation.
                try:
                    points = self.landmarks[valid].copy()
                    if candidate.label_hypothesis == "reflected_labels":
                        points[:, 0] = self.court.length - points[:, 0]
                    jump = np.median(np.linalg.norm(transform(points, candidate.court_to_image)
                                                   - transform(points, self.current.court_to_image), axis=1))
                except ValueError:
                    jump = float("inf")
                if jump > self.settings["max_jump_pixels"]:
                    self.current = None
                    return None, "camera_jump"
            self.current = candidate
            return candidate, "fresh"
        if self.current is not None and index - self.current.frame <= self.settings["max_age_frames"]:
            return self.current, "reused"
        self.current = None
        return None, "unavailable"


class SeededCalibrator:
    """Manual bootstrap and pose re-anchors followed by masked optical flow.

    The manual seed is selected by the user/configuration and is never applied
    silently to unrelated videos. After it is lost, validated pose estimates
    can explicitly re-anchor the same bounded flow machinery.
    """

    def __init__(self, seed_path, video_path, court: Court, settings: dict):
        """Validate the seed's source identity and load image/court correspondences."""
        seed = yaml.safe_load(resolve_path(seed_path).read_text())
        if resolve_path(seed["video"]).resolve() != video_path.resolve():
            raise ValueError("Manual calibration belongs to a different video")
        self.seed, self.court, self.settings = seed, court, settings
        self.current = None
        self.previous_gray = None
        self.features = None
        self.anchor_source = None

    def reset(self) -> None:
        """Invalidate calibration and flow state after a scene cut or flow loss."""
        self.current, self.previous_gray, self.features = None, None, None
        self.anchor_source = None

    def _refresh_features(self, gray: np.ndarray, shape: tuple, boxes: list) -> None:
        """Select court texture outside people for the next flow update."""
        self.previous_gray = gray
        footprint = camera_footprint(self.current, shape, self.court)
        mask = np.zeros_like(gray)
        if len(footprint) >= 3:
            pixels = transform(footprint, self.current.court_to_image)
            cv2.fillConvexPoly(mask, np.rint(pixels).astype(np.int32), 255)
            mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(mask, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), 0, -1)
        self.features = cv2.goodFeaturesToTrack(gray, 250, .015, 15, mask=mask)

    def adopt(self, frame: np.ndarray, calibration: Calibration, boxes: list) -> None:
        """Use a validated pose map as a new optical-flow anchor for this shot."""
        self.current = calibration
        self.anchor_source = "pose"
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._refresh_features(gray, frame.shape, boxes)

    def update(self, frame: np.ndarray, index: int, boxes: list) -> tuple[Calibration | None, str]:
        """Track background court texture, fit motion with RANSAC and reject drift."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if index == self.seed["frame"]:
            if list(frame.shape[:2][::-1]) != self.seed["image_size"]:
                raise ValueError("Manual seed resolution does not match the source")
            pixels = np.array([p["image"] for p in self.seed["points"]], float)
            metric = np.array([p["court"] for p in self.seed["points"]], float)
            self.current = estimate_calibration(pixels, metric, index, frame.shape,
                                                self.settings, self.court)
            if self.current is None:
                raise ValueError("Manual calibration did not pass geometric checks")
            self.current.label_hypothesis = "manual_seed"
            self.anchor_source = "manual"
        elif self.current is not None and self.features is not None and len(self.features) >= 12:
            next_points, status, errors = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, self.features, None)
            if next_points is None:
                self.reset()
                return None, "flow_lost"
            back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, next_points, None)
            if back is None:
                self.reset()
                return None, "flow_lost"
            valid = (status.ravel() == 1) & (reverse_status.ravel() == 1)
            valid &= (np.linalg.norm(back - self.features, axis=2).ravel() < 1.0) & (errors.ravel() < 25)
            if valid.sum() < 12:
                self.reset()
                return None, "flow_lost"
            previous = self.features[valid].reshape(-1, 2)
            current = next_points[valid].reshape(-1, 2)
            motion, inliers = cv2.findHomography(previous, current, cv2.RANSAC, 2.5)
            if motion is None or inliers.sum() < 12 or inliers.mean() < .6:
                self.reset()
                return None, "flow_lost"
            tracked_court = transform(previous, self.current.image_to_court)
            settings = {**self.settings, "min_inliers": 12, "ransac_pixels": 2.5, "max_rmse_pixels": 2.0}
            updated = estimate_calibration(current, tracked_court, index, frame.shape,
                                           settings, self.court)
            if updated is None:
                self.reset()
                return None, "flow_lost"
            updated.label_hypothesis = ("pose_optical_flow" if self.anchor_source == "pose"
                                        else "manual_seed_optical_flow")
            self.current = updated
        else:
            return None, "seed_unavailable"
        self._refresh_features(gray, frame.shape, boxes)
        if index == self.seed["frame"]:
            return self.current, "manual_seed"
        status = "pose_optical_flow" if self.anchor_source == "pose" else "optical_flow"
        return self.current, status
