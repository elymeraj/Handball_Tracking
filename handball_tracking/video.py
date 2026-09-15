"""Streaming OpenCV video I/O with explicit source timestamps."""

from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Iterator
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """Metadata read from the source video container."""

    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration(self) -> float:
        """Return nominal duration in seconds."""
        return self.frames / self.fps

    def to_dict(self) -> dict:
        """Return JSON-compatible metadata including duration."""
        return {**asdict(self), "duration_seconds": self.duration}


def timestamp(frame: int, fps: float) -> float:
    """Convert a zero-based source frame index to nominal video time."""
    if frame < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("frame must be nonnegative and FPS must be positive")
    return frame / fps


def video_info(path: str | Path) -> VideoInfo:
    """Inspect a video and reject unreadable files or invalid metadata."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        info = VideoInfo(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         float(cap.get(cv2.CAP_PROP_FPS)),
                         int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if min(info.width, info.height, info.frames) <= 0:
            raise ValueError(f"Invalid video dimensions or frame count: {path}")
        timestamp(0, info.fps)
        return info
    finally:
        cap.release()


def iter_frames(path: str | Path, start: float = 0, end: float | None = None,
                max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield source indices and BGR frames; end time is exclusive."""
    info = video_info(path)
    if start < 0 or start >= info.duration or (end is not None and end <= start):
        raise ValueError("Require 0 <= start < video duration and end > start")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    first = math.ceil(start * info.fps - 1e-9)
    stop = min(info.frames, math.ceil(end * info.fps - 1e-9) if end else info.frames)
    if max_frames is not None:
        stop = min(stop, first + max_frames)
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for index in range(first, stop):
            success, frame = cap.read()
            if not success:
                raise OSError(f"Video decoding failed at frame {index}: {path}")
            yield index, frame
    finally:
        cap.release()


class VideoWriter:
    """Context-managed writer that rejects container and frame mismatches."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], codec: str = "mp4v"):
        """Create a checked MP4 or AVI writer with the source FPS."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() not in {".mp4", ".avi"}:
            raise ValueError("Output video must end in .mp4 or .avi")
        if len(codec) != 4 or min(size) <= 0 or any(x % 2 for x in size):
            raise ValueError("Codec needs four characters and dimensions must be positive/even")
        self.size = size
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if not self.writer.isOpened():
            raise OSError(f"Cannot initialize {codec} video writer: {path}")

    def write(self, frame: np.ndarray) -> None:
        """Write exactly one BGR frame of the configured size."""
        if frame.shape[:2][::-1] != self.size or frame.dtype != np.uint8:
            raise ValueError("Video frame size or dtype does not match the writer")
        self.writer.write(frame)

    def __enter__(self):
        """Return the open writer."""
        return self

    def __exit__(self, *_):
        """Finalize the container even when processing raises an error."""
        self.writer.release()
