"""Shared typed records; bounding boxes are always pixel xyxy."""

from dataclasses import dataclass

Point = tuple[float, float]
Box = tuple[float, float, float, float]


def center(box: Box) -> Point:
    """Return a floating-point bounding-box centre."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def bottom_center(box: Box) -> Point:
    """Approximate a standing person's ground contact point."""
    return (box[0] + box[2]) / 2, box[3]


def xyxy_to_xywh(box: Box) -> Box:
    """Convert corners to top-left, width and height (not YOLO centre xywh)."""
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError("Bounding-box corners are reversed")
    return x1, y1, x2 - x1, y2 - y1


def xywh_to_xyxy(box: Box) -> Box:
    """Convert top-left, width and height to corners."""
    x, y, width, height = box
    if width < 0 or height < 0:
        raise ValueError("Bounding-box dimensions must be nonnegative")
    return x, y, x + width, y + height


@dataclass
class Track:
    """One object state. Predictions never masquerade as observations."""

    track_id: int
    object_type: str
    bbox: Box
    confidence: float
    observed: bool = True
    interpolated: bool = False
    team_id: int | None = None
    court_xy: Point | None = None

    @property
    def image_xy(self) -> Point:
        """Use feet for people and centre for the ball."""
        return center(self.bbox) if self.object_type == "ball" else bottom_center(self.bbox)
