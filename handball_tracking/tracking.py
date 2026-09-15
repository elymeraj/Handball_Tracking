"""People tracking with ByteTrack and one gated constant-velocity ball track."""

from collections import Counter
import cv2
import numpy as np

from .types import Track, center


class PeopleTracker:
    """Track person boxes unchanged and retain their observed semantic class."""

    def __init__(self, fps: float, settings: dict):
        """Configure ByteTrack using the source frame rate."""
        import supervision as sv
        self.sv = sv
        self.tracker = sv.ByteTrack(track_activation_threshold=settings["activation_threshold"],
                                   lost_track_buffer=settings["lost_buffer_frames"],
                                   minimum_matching_threshold=settings["matching_threshold"],
                                   frame_rate=round(fps))
        self.offset, self.maximum_id = 0, 0

    def reset(self) -> None:
        """Reset at scene cuts, retaining globally distinct IDs across shots."""
        self.offset = self.maximum_id
        self.tracker.reset()

    def update(self, detections: list[dict]) -> list[Track]:
        """Associate real xyxy detections, without a second box-distorting filter."""
        det = self.sv.Detections(xyxy=np.array([d["bbox"] for d in detections], dtype=float).reshape(-1, 4),
                                 confidence=np.array([d["confidence"] for d in detections], dtype=float),
                                 class_id=np.array([d["class_id"] for d in detections], dtype=int))
        tracked = self.tracker.update_with_detections(det)
        records = []
        for box, conf, cls, identifier in zip(tracked.xyxy, tracked.confidence, tracked.class_id, tracked.tracker_id):
            track_id = int(identifier) + self.offset
            self.maximum_id = max(self.maximum_id, track_id)
            records.append(Track(track_id, {0: "goalkeeper", 1: "player", 2: "referee"}[int(cls)],
                                 tuple(float(v) for v in box), float(conf)))
        return records


class BallTracker:
    """Select candidates using confidence and predicted displacement; bound gaps."""

    def __init__(self, fps: float, diagonal: float, settings: dict):
        """Set a resolution-scaled gate and a time-scaled maximum prediction gap."""
        self.gate = diagonal * settings["ball_gate_diagonal_fraction"]
        self.max_gap = max(1, round(settings["ball_max_gap_seconds"] * fps))
        self.reset()

    def reset(self) -> None:
        """Forget the trajectory at scene cuts or prolonged loss."""
        self.position = None
        self.velocity = np.zeros(2)
        self.gap = 0
        self.size = np.zeros(2)
        self.confidence = 0.0

    def update(self, candidates: list[dict]) -> Track | None:
        """Return an observation, explicitly marked short prediction, or missing."""
        predicted = None if self.position is None else self.position + self.velocity
        chosen = None
        if candidates:
            scored = []
            for candidate in candidates:
                point = np.array(center(candidate["bbox"]))
                distance = 0.0 if predicted is None else float(np.linalg.norm(point - predicted))
                if predicted is None or distance <= self.gate * (1 + 0.2 * self.gap):
                    score = candidate["confidence"] - 0.45 * distance / self.gate
                    scored.append((score, candidate, point))
            if scored:
                _, chosen, point = max(scored, key=lambda item: item[0])
        if chosen is not None:
            if self.position is not None:
                # During gaps position was propagated; use innovation about prediction.
                self.velocity = 0.7 * self.velocity + 0.3 * (point - self.position)
            self.position = point
            x1, y1, x2, y2 = chosen["bbox"]
            self.size = np.array([x2 - x1, y2 - y1])
            self.confidence, self.gap = float(chosen["confidence"]), 0
            return Track(0, "ball", tuple(chosen["bbox"]), self.confidence)
        if self.position is None:
            return None
        self.gap += 1
        if self.gap > self.max_gap:
            self.reset()
            return None
        self.position = predicted
        corners = np.r_[self.position - self.size / 2, self.position + self.size / 2]
        return Track(0, "ball", tuple(float(v) for v in corners),
                     self.confidence * (0.7 ** self.gap), observed=False)


class TeamAssigner:
    """Optional manual-colour baseline, with per-track temporal voting."""

    def __init__(self, settings: dict):
        """Keep user-supplied BGR references separate from detector classes."""
        self.settings = settings
        self.references = np.array(settings["reference_bgr"], dtype=np.uint8).reshape(1, -1, 3)
        self.lab = cv2.cvtColor(self.references, cv2.COLOR_BGR2LAB)[0].astype(float)
        self.votes = {}

    def update(self, frame: np.ndarray, tracks: list[Track]) -> None:
        """Assign only outfield players whose torso matches a reference colour."""
        if not self.settings["enabled"]:
            return
        for track in tracks:
            if track.object_type != "player":
                continue
            x1, y1, x2, y2 = track.bbox
            width, height = x2 - x1, y2 - y1
            crop = frame[max(0, int(y1 + .2 * height)):min(frame.shape[0], int(y1 + .55 * height)),
                         max(0, int(x1 + .25 * width)):min(frame.shape[1], int(x2 - .25 * width))]
            if crop.size == 0:
                continue
            color = np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
            distances = np.linalg.norm(self.lab - color, axis=1)
            best = int(distances.argmin())
            if distances[best] <= self.settings["max_color_distance"]:
                votes = self.votes.setdefault(track.track_id, Counter())
                votes[best] += 1
                team, count = votes.most_common(1)[0]
                if count >= 3 and count / votes.total() >= .65:
                    track.team_id = team
