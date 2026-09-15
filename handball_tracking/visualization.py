"""Side-by-side broadcast annotations and metric court visualization."""

from collections import deque

import cv2
import numpy as np

from .geometry import Court, Calibration, transform
from .types import Track
from .analytics import Possession, Event

COLORS = {"player": (232, 175, 55), "goalkeeper": (95, 213, 123),
          "referee": (201, 134, 210), "ball": (63, 221, 255)}


def draw_polyline(image: np.ndarray, points: np.ndarray, color: tuple, thickness: int,
                  dashed: bool = False) -> None:
    """Clip every segment before rasterization, including offscreen court lines."""
    points = np.asarray(points)
    for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
        if not np.isfinite([a, b]).all() or np.max(np.abs([a, b])) > 1e7:
            continue
        if dashed and i % 4 >= 2:
            continue
        visible, a, b = cv2.clipLine((0, 0, image.shape[1], image.shape[0]),
                                    tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)))
        if visible:
            cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


class Renderer:
    """Maintain short trails and render honest calibration/possession status."""

    def __init__(self, court: Court, settings: dict, shape: tuple):
        """Choose even output dimensions and a proportionally scaled court panel."""
        self.court, self.settings = court, settings
        self.source_width = min(settings["output_source_width"], shape[1]) // 2 * 2
        self.height = max(480, round(shape[0] * self.source_width / shape[1]) // 2 * 2)
        self.panel_width = settings["panel_width"] // 2 * 2
        self.size = (self.source_width + self.panel_width, self.height)
        self.scale = min((self.panel_width - 64) / court.length, (self.height - 240) / court.width)
        self.origin = np.array([(self.panel_width - court.length * self.scale) / 2, 100.0])
        self.trails = {}
        self.recent_events = deque(maxlen=3)

    def reset(self) -> None:
        """Clear trails so scene changes are not drawn as physical movement."""
        self.trails.clear()
        self.recent_events.clear()

    def court_pixels(self, points) -> np.ndarray:
        """Map metric coordinates to the panel only after calibrated projection."""
        return np.asarray(points) * self.scale + self.origin

    def render(self, frame: np.ndarray, time: float, tracks: list[Track], calibration: Calibration | None,
               calibration_status: str, fov: np.ndarray, possession: Possession,
               events: list[Event], keypoints=None) -> np.ndarray:
        """Draw detections, court overlay, camera footprint, trails and status."""
        annotated = frame.copy()
        if calibration is not None and self.settings["court_overlay"]:
            for points, dashed in self.court.lines():
                try:
                    projected = transform(points, calibration.court_to_image)
                except ValueError:
                    continue
                draw_polyline(annotated, projected, (120, 245, 220), 2, dashed)
        if self.settings["landmarks"] and keypoints is not None:
            for index, (x, y, confidence) in enumerate(keypoints):
                if confidence >= .5 and x > 0 and y > 0:
                    cv2.circle(annotated, (int(x), int(y)), 4, (255, 200, 80), -1)
                    cv2.putText(annotated, str(index), (int(x) + 4, int(y) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 200, 80), 1)
        for track in tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            color = COLORS[track.object_type]
            carrier = possession.player_id == track.track_id and possession.state == "possessed" and track.object_type != "ball"
            if track.object_type == "ball":
                x, y = map(int, track.image_xy)
                cv2.circle(annotated, (x, y), 12, color, 2)
                label = "Ball" if track.observed else "Ball predicted"
            else:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"{track.object_type.title()} {track.track_id}" + (" | carrier" if carrier else "")
            cv2.putText(annotated, label, (max(0, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (15, 15, 15), 3, cv2.LINE_AA)
            cv2.putText(annotated, label, (max(0, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
        annotated = cv2.resize(annotated, (self.source_width, self.height))
        cv2.rectangle(annotated, (0, self.height - 36), (self.source_width, self.height), (24, 29, 37), -1)
        cv2.putText(annotated, f"VIDEO {time:7.2f}s  |  Calibration: {calibration_status}",
                    (16, self.height - 12), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 233, 237), 1, cv2.LINE_AA)
        panel = np.full((self.height, self.panel_width, 3), (24, 29, 37), dtype=np.uint8)
        cv2.putText(panel, "HANDBALL / COURT VIEW", (30, 38), cv2.FONT_HERSHEY_SIMPLEX, .75, (235, 239, 242), 2, cv2.LINE_AA)
        cv2.putText(panel, "40 x 20 metres  |  Source video time", (30, 67), cv2.FONT_HERSHEY_SIMPLEX, .5, (167, 180, 195), 1, cv2.LINE_AA)
        corners = np.rint(self.court_pixels(self.court.corners)).astype(np.int32)
        cv2.fillConvexPoly(panel, corners, (48, 64, 66))
        if self.settings["camera_fov"] and len(fov) >= 3:
            shade = panel.copy()
            polygon = np.rint(self.court_pixels(fov)).astype(np.int32)
            cv2.fillConvexPoly(shade, polygon, (129, 107, 64))
            panel = cv2.addWeighted(shade, .42, panel, .58, 0)
            cv2.polylines(panel, [polygon], True, (218, 180, 88), 1, cv2.LINE_AA)
        for points, dashed in self.court.lines():
            draw_polyline(panel, self.court_pixels(points), (173, 187, 191), 1, dashed)
        cutoff = time - self.settings["trail_seconds"]
        for key in list(self.trails):
            while self.trails[key] and self.trails[key][0][0] < cutoff:
                self.trails[key].popleft()
            if not self.trails[key]:
                del self.trails[key]
        for track in tracks:
            if track.court_xy is None or not self.court.contains(track.court_xy):
                continue
            key = track.object_type, track.track_id
            trail = self.trails.setdefault(key, deque())
            if track.observed:
                # Break trails across gaps instead of connecting unrelated positions.
                if trail and time - trail[-1][0] > .25:
                    trail.clear()
                trail.append((time, track.court_xy))
            color = COLORS[track.object_type]
            if track.team_id is not None:
                color = [(220, 160, 70), (105, 110, 235)][track.team_id % 2]
            if len(trail) > 1:
                draw_polyline(panel, self.court_pixels([p for _, p in trail]), color, 1)
            pixel = tuple(np.rint(self.court_pixels(track.court_xy)).astype(int))
            cv2.circle(panel, pixel, 5 if track.object_type == "ball" else 4, color, -1 if track.observed else 1)
            if track.object_type != "ball":
                cv2.putText(panel, str(track.track_id), (pixel[0] + 5, pixel[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
                if possession.state == "possessed" and possession.player_id == track.track_id:
                    cv2.circle(panel, pixel, 9, (245, 245, 245), 1)
        bottom = int(self.origin[1] + self.court.width * self.scale + 35)
        for i, (name, color) in enumerate(COLORS.items()):
            x = 30 + i * 145
            cv2.circle(panel, (x, bottom), 4, color, -1)
            cv2.putText(panel, name.title(), (x + 10, bottom + 5), cv2.FONT_HERSHEY_SIMPLEX, .42, (210, 215, 220), 1)
        status = f"Possession: {possession.state}" + (f" / #{possession.player_id}" if possession.player_id is not None else "")
        cv2.putText(panel, status, (30, bottom + 37), cv2.FONT_HERSHEY_SIMPLEX, .55, (229, 231, 235), 1)
        quality = f"Fit: {calibration.rmse_pixels:.1f}px / {calibration.inliers} inliers" if calibration else "Calibration unavailable - no metric positions"
        cv2.putText(panel, quality, (30, bottom + 66), cv2.FONT_HERSHEY_SIMPLEX, .48, (167, 180, 195), 1)
        cv2.putText(panel, "Shaded area: camera footprint | Ball: planar estimate", (30, bottom + 95), cv2.FONT_HERSHEY_SIMPLEX, .43, (167, 180, 195), 1)
        for event in events:
            self.recent_events.append(event)
        for i, event in enumerate(self.recent_events):
            text = f"{event.timestamp_seconds:.2f}s  {event.event_type}"
            cv2.putText(panel, text, (30, bottom + 129 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, .42, (189, 201, 217), 1)
        return np.hstack([annotated, panel])
