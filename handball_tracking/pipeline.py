"""Streaming end-to-end handball analysis with explicit calibration provenance."""

from collections import Counter
from contextlib import ExitStack
from itertools import islice
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np

from .analytics import EventDetector, PossessionEstimator
from .config import configure_runtime, resolve_path
from .detection import Detectors, DetectionCache
from .export import Exporter
from .geometry import Court, Calibrator, SeededCalibrator, camera_footprint, transform
from .tracking import PeopleTracker, BallTracker, TeamAssigner
from .video import video_info, iter_frames, timestamp, VideoWriter
from .visualization import Renderer

LOG = logging.getLogger(__name__)


def scene_change_score(previous: np.ndarray, current: np.ndarray) -> float:
    """Return normalized mean grayscale change for two equal thumbnails."""
    if previous.shape != current.shape:
        raise ValueError("Scene-change thumbnails must have the same shape")
    return float(np.mean(np.abs(current.astype(float) - previous.astype(float))) / 255)


def select_calibration(automatic, automatic_status: str, seeded_result=None):
    """Choose manual flow, fresh pose, pose flow, or a brief pose reuse."""
    if seeded_result is None:
        return automatic, automatic_status, "pose" if automatic is not None else None
    seeded_calibration, seeded_status = seeded_result
    if seeded_calibration is not None and seeded_status in {"manual_seed", "optical_flow"}:
        return seeded_calibration, seeded_status, "seed"
    if automatic is not None and automatic_status == "fresh":
        return automatic, f"pose_{automatic_status}", "pose"
    if seeded_calibration is not None:
        return seeded_calibration, seeded_status, "pose"
    if automatic is not None:
        return automatic, f"pose_{automatic_status}", "pose"
    if seeded_status == "flow_lost":
        return None, seeded_status, None
    if automatic_status == "camera_jump":
        return None, "pose_camera_jump", None
    return None, "unavailable", None


def run_pipeline(config: dict, input_path: str | Path, output_path: str | Path,
                 output_dir: str | Path | None = None, start: float = 0,
                 end: float | None = None, max_frames: int | None = None,
                 cache_dir: str | Path | None = None, calibration_seed: str | Path | None = None) -> dict:
    """Analyze a bounded stream and write video, trajectories, events and diagnostics.

    The optional manual seed is tied to one source video/frame. Its optical-flow
    map is preferred while valid; validated pose maps can take over after loss.
    Missing or invalid projections stay null. All exported timestamps refer to
    the source, not to the clipped output.
    """
    configure_runtime()
    input_path, output_path = resolve_path(input_path), resolve_path(output_path)
    output_dir = resolve_path(output_dir) if output_dir else output_path.parent / output_path.stem
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output must not overwrite the input video")
    metadata = video_info(input_path)
    shape = (metadata.height, metadata.width, 3)
    court = Court(**config["court"])
    auto_calibrator = Calibrator(court, config["calibration"])
    seeded = SeededCalibrator(calibration_seed, input_path, court, config["calibration"]) if calibration_seed else None
    if seeded and abs(start - seeded.seed["frame"] / metadata.fps) > 1 / metadata.fps:
        raise ValueError("Start at the manual calibration seed frame; trim after calibration if needed")
    people_tracker = PeopleTracker(metadata.fps, config["tracking"])
    ball_tracker = BallTracker(metadata.fps, np.hypot(metadata.width, metadata.height), config["tracking"])
    teams = TeamAssigner(config["teams"])
    possession_estimator = PossessionEstimator(config["possession"])
    event_detector = EventDetector(court, config["events"])
    renderer = Renderer(court, config["visualization"], shape)
    cache = DetectionCache(resolve_path(cache_dir), input_path, config) if cache_dir else None
    detectors = None
    counts, calibration_counts, auto_counts, event_counts = Counter(), Counter(), Counter(), Counter()
    identities = set()
    scene, previous_thumbnail = 0, None
    previous_calibration_source = None
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        writer = stack.enter_context(VideoWriter(output_path, metadata.fps, renderer.size, config["visualization"]["codec"]))
        exporter = stack.enter_context(Exporter(output_dir))
        stream = iter_frames(input_path, start, end, max_frames)
        stack.callback(stream.close)
        while batch := list(islice(stream, config["runtime"]["batch_size"])):
            predictions = [cache.read(index) if cache else None for index, _ in batch]
            missing = [i for i, item in enumerate(predictions) if item is None]
            if missing:
                if detectors is None:
                    LOG.info("Loading trained YOLO models")
                    detectors = Detectors(config)
                inferred = detectors.predict([batch[i][1] for i in missing])
                for i, prediction in zip(missing, inferred):
                    predictions[i] = prediction
                    if cache:
                        cache.write(batch[i][0], prediction)
            for (index, frame), prediction in zip(batch, predictions):
                clock = timestamp(index, metadata.fps)
                thumbnail = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))
                cut = (previous_thumbnail is not None
                       and scene_change_score(previous_thumbnail, thumbnail)
                       > config["calibration"]["scene_cut_threshold"])
                previous_thumbnail = thumbnail
                if cut:
                    scene += 1
                    people_tracker.reset()
                    ball_tracker.reset()
                    auto_calibrator.reset()
                    if seeded:
                        seeded.reset()
                    possession_estimator.reset()
                    event_detector.reset()
                    renderer.reset()
                    teams.votes.clear()
                    previous_calibration_source = None
                people = people_tracker.update(prediction["people"])
                ball = ball_tracker.update(prediction["ball"])
                teams.update(frame, people)
                keypoints = np.array(prediction["keypoints"]) if prediction["keypoints"] is not None else None
                automatic, auto_status = auto_calibrator.update(keypoints, index, shape)
                auto_counts[auto_status] += 1
                seeded_result = (seeded.update(frame, index, [p["bbox"] for p in prediction["people"]])
                                 if seeded else None)
                calibration, status, calibration_source = select_calibration(
                    automatic, auto_status, seeded_result)
                if seeded and calibration is not None and status in {"pose_fresh", "pose_reused"}:
                    seeded.adopt(frame, calibration, [p["bbox"] for p in prediction["people"]])
                tracks = people + ([ball] if ball else [])
                fov = np.empty((0, 2))
                if calibration:
                    fov = camera_footprint(calibration, shape, court)
                    if len(fov) < 3:
                        calibration, status = None, "invalid_footprint"
                        calibration_source = None
                    else:
                        for track in tracks:
                            try:
                                point = transform([track.image_xy], calibration.image_to_court)[0]
                            except ValueError:
                                continue
                            if court.contains(point, margin=1.5 if track.object_type == "ball" else 0.0):
                                track.court_xy = tuple(float(x) for x in point)
                # A loss or change of calibration source breaks metric velocity,
                # possession evidence, event history and rendered court trails.
                if (status in {"camera_jump", "pose_camera_jump", "flow_lost", "invalid_footprint"}
                        or (previous_calibration_source is not None
                            and calibration_source != previous_calibration_source)):
                    possession_estimator.reset()
                    event_detector.reset()
                    renderer.reset()
                previous_calibration_source = calibration_source
                possession = possession_estimator.update(clock, people, ball)
                events = event_detector.update(index, clock, people, ball, possession)
                calibration_counts[status] += 1
                counts["frames"] += 1
                counts["calibrated_frames"] += calibration is not None
                counts["ball_observed_frames"] += ball is not None and ball.observed
                counts["ball_predicted_frames"] += ball is not None and not ball.observed
                counts["ball_projected_frames"] += ball is not None and ball.court_xy is not None
                counts["possession_frames"] += possession.state == "possessed"
                for person in people:
                    counts[person.object_type + "_observations"] += 1
                    identities.add(person.track_id)
                for event in events:
                    event_counts[event.event_type] += 1
                exporter.frame(index, clock, scene, tracks, possession, calibration, status, events, fov)
                image = renderer.render(frame, clock, tracks, calibration, status, fov, possession, events, keypoints)
                writer.write(image)
                if counts["frames"] == 1 or counts["frames"] % 25 == 0:
                    cv2.imwrite(str(output_dir / f"frame_{index:06d}.jpg"), image)
                if counts["frames"] == 1:
                    cv2.imwrite(str(output_dir / "preview.jpg"), image)
                if ball and ball.observed and ball.court_xy and not (output_dir / "ball_example.jpg").exists():
                    cv2.imwrite(str(output_dir / "ball_example.jpg"), image)
                if counts["frames"] % 10 == 0:
                    LOG.info("Processed %d frames; calibrated %d; observed ball %d", counts["frames"], counts["calibrated_frames"], counts["ball_observed_frames"])
    elapsed = time.perf_counter() - started
    output_metadata = video_info(output_path)
    if output_metadata.frames != counts["frames"]:
        raise OSError("Encoded video frame count does not match processed frames")
    summary = {"input": str(input_path), "output": str(output_path), "source_metadata": metadata.to_dict(),
               "output_metadata": output_metadata.to_dict(), "counts": dict(counts), "distinct_person_ids": len(identities),
               "calibration_status": dict(calibration_counts), "automatic_calibration_status": dict(auto_counts),
               "calibration_mode": ("manual_seed_and_pose_anchors_with_optical_flow"
                                    if seeded else "pose_model"),
               "events": dict(event_counts), "wall_seconds": elapsed,
               "processing_fps": counts["frames"] / elapsed,
               "projection_availability": counts["calibrated_frames"] / counts["frames"],
               "config": config, "start_seconds": start, "end_seconds": end,
               "max_frames": max_frames, "cache_enabled": cache is not None,
               "inference_device": detectors.device if detectors else "cache_only",
               "limitations": ["Planar ball coordinates are approximate for airborne balls",
                               "Event candidates and team colours are unvalidated heuristics",
                               "Track IDs identify tracklets, not named athletes"]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    LOG.info("Saved %s and analysis files in %s", output_path, output_dir)
    return summary
