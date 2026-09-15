"""Streaming trajectory, possession, calibration and event exports."""

import csv
import json
from pathlib import Path
from contextlib import ExitStack

from .types import Track
from .analytics import Possession, Event
from .geometry import Calibration

TRAJECTORY_FIELDS = ["frame", "timestamp_seconds", "scene_id", "track_id", "object_type", "team_id",
                     "image_x", "image_y", "court_x_m", "court_y_m", "confidence", "observed", "interpolated", "status"]


class Exporter:
    """Write rows immediately so a long match does not accumulate in RAM."""

    def __init__(self, directory: Path):
        """Open the four CSV outputs and a JSONL event stream."""
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.stack = ExitStack()
        self.trajectories = self._csv("trajectories.csv", TRAJECTORY_FIELDS)
        self.possession = self._csv("possession.csv", ["frame", "timestamp_seconds", "state", "player_id", "team_id"])
        self.calibration = self._csv("calibration.csv", ["frame", "timestamp_seconds", "status", "age_frames", "inliers", "candidates", "rmse_pixels", "label_hypothesis"])
        self.events = self._csv("events.csv", list(Event.__dataclass_fields__))
        self.event_jsonl = self.stack.enter_context((directory / "events.jsonl").open("w"))
        self.calibration_jsonl = self.stack.enter_context((directory / "calibration.jsonl").open("w"))

    def _csv(self, name: str, fields: list[str]):
        """Create a CSV writer with a header even if no rows are produced."""
        stream = self.stack.enter_context((self.directory / name).open("w", newline=""))
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        return writer

    def frame(self, frame: int, time: float, scene: int, tracks: list[Track],
              possession: Possession, calibration: Calibration | None, status: str,
              events: list[Event], fov) -> None:
        """Store measurements and uncertainty without converting missing data to zero."""
        for track in tracks:
            image = track.image_xy
            court = track.court_xy or (None, None)
            self.trajectories.writerow(dict(frame=frame, timestamp_seconds=time, scene_id=scene,
                track_id=track.track_id, object_type=track.object_type, team_id=track.team_id,
                image_x=image[0], image_y=image[1], court_x_m=court[0], court_y_m=court[1],
                confidence=track.confidence, observed=track.observed, interpolated=track.interpolated,
                status="observed" if track.observed else "predicted"))
        if not any(t.object_type == "ball" for t in tracks):
            self.trajectories.writerow(dict(frame=frame, timestamp_seconds=time, scene_id=scene, track_id=0,
                                            object_type="ball", observed=False, interpolated=False, status="missing"))
        self.possession.writerow(dict(frame=frame, timestamp_seconds=time, **possession.__dict__))
        self.calibration.writerow(dict(frame=frame, timestamp_seconds=time, status=status,
            age_frames=frame-calibration.frame if calibration else None,
            inliers=calibration.inliers if calibration else 0, candidates=calibration.candidates if calibration else 0,
            rmse_pixels=calibration.rmse_pixels if calibration else None,
            label_hypothesis=calibration.label_hypothesis if calibration else None))
        self.calibration_jsonl.write(json.dumps({"frame": frame, "timestamp_seconds": time,
            "status": status, "image_to_court": calibration.image_to_court.tolist() if calibration else None,
            "court_to_image": calibration.court_to_image.tolist() if calibration else None,
            "camera_footprint_m": fov.tolist()}, allow_nan=False) + "\n")
        for event in events:
            self.events.writerow(event.to_dict())
            self.event_jsonl.write(json.dumps(event.to_dict(), allow_nan=False) + "\n")

    def __enter__(self):
        """Return the open export context."""
        return self

    def __exit__(self, *_):
        """Close all streams on success or failure."""
        self.stack.close()
