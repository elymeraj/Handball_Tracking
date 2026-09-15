"""Temporal possession and explicitly heuristic event candidates.

A planar ball projection is an approximation for an airborne ball. Candidate
labels are evidence for human review, never official scoring or foul decisions.
"""

from dataclasses import asdict, dataclass
import numpy as np

from .geometry import Court
from .types import Track


@dataclass
class Possession:
    """Three-state possession estimate with optional player/team identity."""

    state: str = "uncertain"
    player_id: int | None = None
    team_id: int | None = None


class PossessionEstimator:
    """Confirm carriers over time and require stronger evidence before switches."""

    def __init__(self, settings: dict):
        """Initialize thresholds expressed in seconds and metres."""
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        """Clear temporal evidence at a cut or calibration discontinuity."""
        self.owner = None
        self.pending = None
        self.pending_since = 0.0
        self.last_supported = -float("inf")
        self.previous_ball = None

    def update(self, time: float, people: list[Track], ball: Track | None) -> Possession:
        """Estimate possession only from observed, calibrated ball positions."""
        if ball is None or not ball.observed or ball.court_xy is None:
            self.pending = None
            self.previous_ball = None
            if time - self.last_supported > self.settings["release_seconds"]:
                self.owner = None
            return Possession()
        position = np.array(ball.court_xy)
        speed = 0.0
        if self.previous_ball is not None:
            previous_time, previous = self.previous_ball
            if time > previous_time:
                speed = np.linalg.norm(position - previous) / (time - previous_time)
        self.previous_ball = time, position
        distances = [(float(np.linalg.norm(position - track.court_xy)), track) for track in people
                     if track.object_type in {"player", "goalkeeper"} and track.court_xy is not None]
        distances.sort(key=lambda item: item[0])
        if not distances:
            self.pending = None
            if time - self.last_supported > self.settings["release_seconds"]:
                self.owner = None
            return Possession()
        eligible = [item for item in distances if item[0] <= self.settings["distance_metres"]]
        if speed > self.settings["max_ball_speed_mps"]:
            eligible = []
        if not eligible:
            self.pending = None
            if time - self.last_supported > self.settings["release_seconds"]:
                self.owner = None
                return Possession("free")
            return Possession()
        distance, candidate = eligible[0]
        old = next((item for item in eligible if item[1].track_id == self.owner), None)
        if old is not None and old[0] <= distance + self.settings["switch_margin_metres"]:
            candidate = old[1]
        if candidate.track_id == self.owner:
            self.last_supported = time
            self.pending = None
            return Possession("possessed", self.owner, candidate.team_id)
        if self.pending != candidate.track_id:
            self.pending, self.pending_since = candidate.track_id, time
        if time - self.pending_since >= self.settings["confirmation_seconds"]:
            self.owner, self.last_supported = candidate.track_id, time
            self.pending = None
            return Possession("possessed", self.owner, candidate.team_id)
        return Possession()


@dataclass
class Event:
    """Timestamped review candidate with evidence and nullable actor identities."""

    event_type: str
    frame: int
    timestamp_seconds: float
    player_id: int | None
    team_id: int | None
    related_player_id: int | None
    evidence: str
    status: str = "heuristic_candidate"
    confidence: float | None = None

    def to_dict(self) -> dict:
        """Serialize without inventing a calibrated probability."""
        return asdict(self)


class EventDetector:
    """Deduplicated possession transitions, shot/goal/save and optional foul cues."""

    def __init__(self, court: Court, settings: dict):
        """Initialize event rules; learned event detection is not available."""
        self.court, self.settings = court, settings
        self.last_emission = {}
        self.reset()

    def reset(self) -> None:
        """Forget trajectory evidence across discontinuities, retaining cooldowns."""
        self.previous_ball = None
        self.last_owner = None
        self.last_owner_time = -float("inf")
        self.shot = None
        self.previous_people = {}
        self.contact_since = {}

    def update(self, frame: int, time: float, people: list[Track], ball: Track | None,
               possession: Possession) -> list[Event]:
        """Emit only events supported by observed consecutive geometry."""
        events = []

        def emit(kind: str, actor: Track | None, related: int | None, evidence: str) -> None:
            """Deduplicate a rule by type/actors within a time-based cooldown."""
            player_id = actor.track_id if actor else None
            key = kind, player_id, related
            if time - self.last_emission.get(key, -float("inf")) >= self.settings["cooldown_seconds"]:
                events.append(Event(kind, frame, time, player_id, actor.team_id if actor else None,
                                    related, evidence))
                self.last_emission[key] = time

        by_id = {p.track_id: p for p in people}
        if possession.state == "possessed":
            current = by_id.get(possession.player_id)
            if self.last_owner is not None and possession.player_id != self.last_owner.track_id:
                if time - self.last_owner_time <= 2.0:
                    emit("possession_change", current, self.last_owner.track_id,
                         "Different player confirmed by temporal possession estimator; may be a same-team pass")
            if current is not None:
                self.last_owner, self.last_owner_time = current, time
        actor = self.last_owner if time - self.last_owner_time <= 2.0 else None
        observed = ball is not None and ball.observed and ball.court_xy is not None
        if observed:
            point = np.array(ball.court_xy)
            if self.previous_ball is not None:
                last_time, last_point = self.previous_ball
                dt = time - last_time
                if 0 < dt <= 0.12:
                    velocity = (point - last_point) / dt
                    far, near = (self.court.width - self.court.goal_width) / 2, (self.court.width + self.court.goal_width) / 2
                    scored = False
                    for goal_x, direction in ((0, -1), (self.court.length, 1)):
                        dx = point[0] - last_point[0]
                        crossing = dx * direction > 0 and (last_point[0] - goal_x) * direction < 0 <= (point[0] - goal_x) * direction
                        if crossing:
                            ratio = (goal_x - last_point[0]) / dx
                            crossing_y = last_point[1] + ratio * (point[1] - last_point[1])
                            if far <= crossing_y <= near:
                                emit("goal_candidate", actor, None,
                                     "Two observed planar ball centres cross the goal line between posts; ball height and full-ball crossing are unknown")
                                self.shot, scored = None, True
                        goal_distance = (goal_x - point[0]) * direction
                        if not scored and velocity[0] * direction >= self.settings["shot_speed_mps"] and 0 < goal_distance <= self.settings["shot_max_distance_metres"]:
                            arrival = (goal_x - point[0]) / velocity[0]
                            predicted_y = point[1] + arrival * velocity[1]
                            if far <= predicted_y <= near and self.shot is None:
                                emit("shot_candidate", actor, None, "Observed planar velocity points toward the goal mouth")
                                self.shot = (time, goal_x, actor)
            self.previous_ball = time, point
        else:
            self.previous_ball = None
        if self.shot is not None:
            shot_time, goal_x, shooter = self.shot
            if time - shot_time > self.settings["save_window_seconds"]:
                self.shot = None
            elif possession.state == "possessed":
                carrier = by_id.get(possession.player_id)
                if carrier and carrier.object_type == "goalkeeper" and carrier.court_xy is not None:
                    if abs(carrier.court_xy[0] - goal_x) <= 6:
                        emit("save_candidate", carrier, shooter.track_id if shooter else None,
                             "Confirmed goalkeeper possession after a recent shot candidate at that goal")
                        self.shot = None
        if self.settings["foul_candidates"]:
            # Optional review cue only: close contact followed by abrupt carrier stop.
            for person in people:
                if person.court_xy is None or person.object_type != "player":
                    continue
                old = self.previous_people.get(person.track_id)
                if old and time > old[0]:
                    dt = time - old[0]
                    speed = np.linalg.norm(np.array(person.court_xy) - old[1]) / dt
                    opponents = [p for p in people if p.track_id != person.track_id and p.object_type == "player"
                                 and p.court_xy is not None and person.team_id is not None and p.team_id is not None
                                 and p.team_id != person.team_id and np.linalg.norm(np.array(p.court_xy) - person.court_xy) < .9]
                    if opponents and old[2] > 2 and speed < .5 and actor and actor.track_id == person.track_id:
                        emit("foul_review_candidate", person, opponents[0].track_id,
                             "Abrupt recent-carrier stop near an opposing player; ordinary contact can trigger this rule")
                else:
                    speed = 0.0
                self.previous_people[person.track_id] = (time, np.array(person.court_xy), speed)
        return events
