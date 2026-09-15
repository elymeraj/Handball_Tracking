"""Regression checks for geometry, temporal reasoning and structured exports."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from handball_tracking.analytics import EventDetector, Possession, PossessionEstimator
from handball_tracking.config import load_config, resolve_path
from handball_tracking.export import Exporter
from handball_tracking.geometry import (Court, Calibration, Calibrator,
                                        estimate_calibration, transform,
                                        camera_footprint, load_landmarks,
                                        projected_court_is_plausible)
from handball_tracking.pipeline import scene_change_score, select_calibration
from handball_tracking.tracking import BallTracker, PeopleTracker
from handball_tracking.types import Track, bottom_center, center, xywh_to_xyxy, xyxy_to_xywh
from handball_tracking.video import timestamp, video_info, iter_frames, VideoWriter


@pytest.fixture
def config():
    """Use the same thresholds as the public entry point."""
    return load_config()


def person(identifier=1, point=(10, 10), kind="player"):
    """Create a calibrated person measurement for temporal tests."""
    return Track(identifier, kind, (0, 0, 20, 50), .9, court_xy=point)


def ball(point=(10, 10), observed=True):
    """Create an explicitly observed or predicted ball measurement."""
    return Track(0, "ball", (1, 1, 3, 3), .8, observed=observed, court_xy=point)


def test_box_conventions():
    """Moving a box centre must not confuse x2/y2 with box dimensions."""
    box = (100, 50, 160, 170)
    assert xyxy_to_xywh(box) == (100, 50, 60, 120)
    assert xywh_to_xyxy(xyxy_to_xywh(box)) == box
    assert center(box) == (130, 110)
    assert bottom_center(box) == (130, 170)
    with pytest.raises(ValueError):
        xyxy_to_xywh((10, 0, 5, 2))


def test_homography_round_trip_and_outlier_rejection(config):
    """RANSAC fits known geometry despite a bad correspondence."""
    metric = np.array([[0, 0], [40, 0], [40, 20], [0, 20], [20, 10], [20, 0], [20, 20], [4, 10]], float)
    expected = np.array([[20, 4, 100], [1, 15, 80], [.005, .001, 1]], float)
    pixels = transform(metric, expected)
    pixels[-1] += [180, -150]
    fit = estimate_calibration(pixels, metric, 0, (600, 1000),
                               config["calibration"], Court())
    assert fit is not None and fit.inliers == 7
    projected = transform([[10, 8]], fit.court_to_image)
    np.testing.assert_allclose(transform(projected, fit.image_to_court), [[10, 8]], atol=1e-6)
    np.testing.assert_allclose(projected, transform([[10, 8]], expected), atol=.01)


@pytest.mark.parametrize("points", [np.array([[0, 0], [1, 1], [2, 2]]), np.array([[i, i] for i in range(7)])])
def test_degenerate_homography_rejected(points, config):
    """Too few or collinear landmarks cannot calibrate a plane."""
    assert estimate_calibration(points, points, 0, (480, 640), config["calibration"]) is None


def test_projection_horizon():
    """Do not emit infinite metric positions at a homography pole."""
    matrix = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -2]], float)
    with pytest.raises(ValueError):
        transform([[2, 3]], matrix)


def test_full_court_cannot_cross_projective_horizon():
    """A locally low-residual fit is unsafe when the court folds at infinity."""
    court = Court()
    affine = np.array([[20, 0, 100], [0, 20, 50], [0, 0, 1]], float)
    crossing = np.array([[20, 0, 100], [0, 20, 50], [.05, 0, -1]], float)
    assert projected_court_is_plausible(affine, court)
    assert not projected_court_is_plausible(crossing, court)


def test_pose_fallback_after_seed_loss():
    """A lost manual flow map can fall back to an independently valid pose map."""
    matrix = np.eye(3)
    pose = Calibration(matrix, matrix, 6, 6, 1.0, 20)
    selected = select_calibration(pose, "fresh", (None, "flow_lost"))
    assert selected == (pose, "pose_fresh", "pose")
    assert select_calibration(None, "unavailable", (None, "flow_lost")) == (
        None, "flow_lost", None)


def test_pose_flow_bridges_missing_pose_frames():
    """Pose-anchored optical flow is preferred over a stale or absent pose map."""
    matrix = np.eye(3)
    propagated = Calibration(matrix, matrix, 12, 20, .4, 21, "pose_optical_flow")
    selected = select_calibration(None, "unavailable", (propagated, "pose_optical_flow"))
    assert selected == (propagated, "pose_optical_flow", "pose")


def test_scene_change_score():
    """Scene-cut evidence is normalized and requires matching thumbnails."""
    black = np.zeros((4, 6), dtype=np.uint8)
    white = np.full((4, 6), 255, dtype=np.uint8)
    assert scene_change_score(black, black) == 0
    assert scene_change_score(black, white) == 1
    with pytest.raises(ValueError):
        scene_change_score(black, white[:, :-1])


def test_court_validity_and_fov():
    """Camera footprint is the clipped image plane, not arbitrary scaling."""
    court = Court()
    assert court.contains((40, 20)) and not court.contains((41, 10))
    assert not court.contains((float("nan"), 10))
    h = np.array([[20, 0, -200], [0, 20, 0], [0, 0, 1]], float)
    cal = Calibration(np.linalg.inv(h), h, 8, 8, 0, 0)
    footprint = camera_footprint(cal, (401, 401), court)
    assert len(footprint) == 4
    np.testing.assert_allclose(footprint.min(axis=0), [10, 0], atol=.01)
    np.testing.assert_allclose(footprint.max(axis=0), [30, 20], atol=.01)
    assert all(court.contains(p) for p in footprint)


def test_true_landmark_order():
    """Protect the actual dataset order against the old diagram permutation."""
    points, enabled = load_landmarks("configs/court_landmarks.yaml", Court())
    np.testing.assert_equal(points[8], [20, 0])
    np.testing.assert_equal(points[22], [40, 0])
    np.testing.assert_equal(points[15], [4, 10])
    assert not enabled[11:15].any()


def test_stale_calibration_expires(config):
    """Rejected observations can only reuse calibration for the configured gap."""
    calibrator = Calibrator(Court(), config["calibration"])
    h = np.eye(3)
    calibrator.current = Calibration(h, h, 8, 8, 0, 0)
    assert calibrator.update(None, 1, (480, 640))[1] == "reused"
    assert calibrator.update(None, 3, (480, 640)) == (None, "unavailable")


def test_timestamp():
    """Use source FPS and indices, including fractional FPS."""
    assert timestamp(50, 25) == 2
    assert timestamp(300, 29.97) == pytest.approx(10.01001001)
    with pytest.raises(ValueError):
        timestamp(10, 0)


def test_ball_candidate_order_and_bounded_missing(config):
    """A distant candidate cannot overwrite a coherent ball just by coming last."""
    tracker = BallTracker(25, 1000, config["tracking"])
    first = {"bbox": [100, 100, 110, 110], "confidence": .8}
    second = {"bbox": [110, 100, 120, 110], "confidence": .7}
    false = {"bbox": [700, 700, 710, 710], "confidence": .95}
    assert tracker.update([first]).bbox == tuple(first["bbox"])
    assert tracker.update([second, false]).bbox == tuple(second["bbox"])
    prediction = tracker.update([])
    assert not prediction.observed and not prediction.interpolated
    for _ in range(tracker.max_gap):
        prediction = tracker.update([])
    assert prediction is None


def test_people_classes_boxes_and_ids(config):
    """Keep real semantic classes, measured corners and IDs across frames/cuts."""
    tracker = PeopleTracker(25, config["tracking"])
    detections = [{"bbox": [100*i, 50, 100*i+40, 180], "confidence": .95, "class_id": i} for i in range(3)]
    first = tracker.update(detections)
    second = tracker.update(detections)
    assert {t.object_type for t in first} == {"player", "goalkeeper", "referee"}
    assert [t.bbox for t in first] == [tuple(d["bbox"]) for d in detections]
    assert [t.track_id for t in first] == [t.track_id for t in second]
    tracker.reset()
    third = tracker.update(detections)
    assert min(t.track_id for t in third) > max(t.track_id for t in first)


def test_possession_confirmation_switch_and_missing(config):
    """One noisy nearest neighbour is insufficient to change possession."""
    estimator = PossessionEstimator(config["possession"])
    players = [person(1, (10, 10)), person(2, (12.5, 10))]
    assert estimator.update(0, players, ball()).state == "uncertain"
    assert estimator.update(.2, players, ball()).player_id == 1
    assert estimator.update(.25, players, ball((12.5, 10))).player_id is None
    estimator.update(.4, players, ball((12.5, 10)))
    estimator.update(.5, players, ball((12.5, 10)))
    assert estimator.update(.6, players, ball((12.5, 10))).player_id == 2
    assert estimator.update(.65, players, ball(observed=False)).state == "uncertain"
    assert estimator.update(1, players, None).state == "uncertain"
    assert estimator.owner is None


def test_goal_candidate_requires_observation_and_is_deduplicated(config):
    """Two observed crossings emit one review candidate; predictions cannot score."""
    detector = EventDetector(Court(), config["events"])
    free = Possession("free")
    detector.update(0, 0, [], ball((39.8, 10)), free)
    events = detector.update(1, .04, [], ball((40.2, 10)), free)
    assert [e.event_type for e in events] == ["goal_candidate"]
    assert events[0].confidence is None
    detector.update(2, .08, [], ball((39.8, 10)), free)
    assert not detector.update(3, .12, [], ball((40.2, 10)), free)
    detector.reset()
    detector.update(100, 4, [], ball((39.8, 10)), free)
    assert not detector.update(101, 4.04, [], ball((40.2, 10), False), free)


def test_possession_change_player_association(config):
    """A stable carrier change includes both players and is emitted once."""
    detector = EventDetector(Court(), config["events"])
    players = [person(1), person(2)]
    assert not detector.update(0, 0, players, None, Possession("possessed", 1))
    events = detector.update(5, .2, players, None, Possession("possessed", 2))
    assert len(events) == 1 and events[0].related_player_id == 1 and events[0].player_id == 2
    assert not detector.update(6, .24, players, None, Possession("possessed", 2))


def test_export_nulls_and_empty_events(tmp_path):
    """A missing ball is an explicit row, and empty events still have a header."""
    with Exporter(tmp_path) as exporter:
        exporter.frame(25, 1.0, 0, [person()], Possession(), None, "unavailable", [], np.empty((0, 2)))
    rows = list(csv.DictReader((tmp_path / "trajectories.csv").open()))
    assert len(rows) == 2 and rows[1]["status"] == "missing"
    assert rows[1]["court_x_m"] == "" and rows[1]["image_x"] == ""
    assert rows[0]["timestamp_seconds"] == "1.0"
    assert list(csv.DictReader((tmp_path / "events.csv").open())) == []
    assert json.loads((tmp_path / "calibration.jsonl").read_text())["image_to_court"] is None


def test_video_clip_and_writer(tmp_path):
    """Check encoded dimensions, source FPS and clipping without YOLO inference."""
    path = tmp_path / "clip.mp4"
    with VideoWriter(path, 25, (64, 48)) as writer:
        for i in range(10):
            writer.write(np.full((48, 64, 3), i * 20, dtype=np.uint8))
    info = video_info(path)
    assert (info.frames, info.fps, info.width, info.height) == (10, 25, 64, 48)
    assert [i for i, _ in iter_frames(path, start=.08, end=.2)] == [2, 3, 4]
    with pytest.raises(ValueError):
        list(iter_frames(path, end=-1))


def test_no_people_does_not_imply_free_ball(config):
    """Missing person observations leave possession uncertain."""
    estimator = PossessionEstimator(config["possession"])
    assert estimator.update(0, [], ball()).state == "uncertain"


def test_save_candidate_after_confirmed_keeper_possession(config):
    """Require a recent goal-directed shot before labeling a save candidate."""
    detector = EventDetector(Court(), config["events"])
    keeper = person(8, (37, 10), "goalkeeper")
    detector.update(0, 0, [keeper], ball((34, 10)), Possession("free"))
    shot = detector.update(1, .04, [keeper], ball((35, 10)), Possession("free"))
    assert any(e.event_type == "shot_candidate" for e in shot)
    saved = detector.update(8, .32, [keeper], ball((37, 10)), Possession("possessed", 8))
    assert [e.event_type for e in saved] == ["save_candidate"]
    assert saved[0].player_id == 8


def test_cache_invalidates_on_settings_or_contents(tmp_path, config):
    """Explicit inference cache reuse cannot survive changed video/model settings."""
    from handball_tracking.detection import DetectionCache
    video = tmp_path / "source.mp4"
    video.write_bytes(b"sample content")
    for name in ("people", "ball", "court"):
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        config["models"][name]["path"] = str(path)
    first = DetectionCache(tmp_path / "cache", video, config)
    first.write(10, {"people": [], "ball": [], "keypoints": None})
    assert first.read(10)["people"] == [] and first.read(11) is None
    config["models"]["ball"]["confidence"] += .1
    second = DetectionCache(tmp_path / "cache", video, config)
    assert second.read(10) is None
    video.write_bytes(b"different source")
    third = DetectionCache(tmp_path / "cache", video, config)
    assert third.directory != second.directory


def test_camera_footprint_near_horizon_is_finite():
    """Homogeneous clipping does not join frame corners through infinity."""
    court = Court()
    h = np.array([[15, 0, 0], [0, 15, 0], [.04, 0, -.2]], float)
    calibration = Calibration(np.linalg.inv(h), h, 6, 6, 0, 0)
    footprint = camera_footprint(calibration, (600, 900), court)
    assert len(footprint) >= 3 and np.isfinite(footprint).all()
    assert all(court.contains(p) for p in footprint)
