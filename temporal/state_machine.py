"""
Temporal State Machine & Fall Event Engine.
Maintains state per tracked individual (NORMAL -> CANDIDATE -> FALL).
Calculates true fall confidence, prevents duplicates, and formats structured telemetry.
"""

from collections import deque
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import uuid
import numpy as np

from core.config import TemporalConfig
from core.telemetry import (
    FallCandidateState,
    FallDetectionEvent,
    KinematicFeatures,
    PostureType,
)
from temporal.posture import PostureClassifier
from vision.kinematics import KinematicsEngine


class TrackState:
    """Tracks state and kinematics for a specific person ID over time."""

    def __init__(self, track_id: int, config: Optional[TemporalConfig] = None):
        self.track_id = track_id
        self.cfg = config or TemporalConfig()
        self.state = FallCandidateState.NORMAL
        
        # Sliding history: deque of (timestamp, centroid_y, height, centroid_x)
        self.hist: Deque[Tuple[float, float, float, float]] = deque()
        self.posture_hist: Deque[Tuple[float, PostureType]] = deque()

        self.lying_since: Optional[float] = None
        self.last_lying_t: Optional[float] = None
        self.candidate_since: Optional[float] = None
        self.recent_drop_t: Optional[float] = None
        self.last_alert_t: Optional[float] = None
        self.alerted: bool = False

        self.last_drop_fraction: float = 0.0
        self.last_fall_score: float = 0.0
        self.current_posture: PostureType = PostureType.UNKNOWN
        self.last_box: Optional[List[int]] = None
        self.last_ratio: float = 1.0
        self.last_torso_angle: Optional[float] = None
        self.last_person_conf: float = 1.0

    def update(
        self,
        t: float,
        box: List[int],
        torso_angle: Optional[float],
        person_conf: float = 1.0,
        joint_metrics: Optional[Dict[str, Any]] = None,
        frame_height: Optional[int] = None,
    ) -> Tuple[KinematicFeatures, Optional[FallDetectionEvent]]:
        """
        Updates the track with new frame measurements.
        
        Args:
            t: Video timestamp in seconds.
            box: Bounding box [x1, y1, x2, y2].
            torso_angle: Torso inclination angle in degrees.
            person_conf: YOLO detection confidence score.
            joint_metrics: Additional joint measurements from MediaPipe.
            
        Returns:
            Tuple of (KinematicFeatures, Optional[FallDetectionEvent]).
        """
        x1, y1, x2, y2 = box
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        ratio = w / h

        self.last_box = box
        self.last_ratio = ratio
        self.last_torso_angle = torso_angle
        self.last_person_conf = person_conf

        # Sliding window maintenance
        self.hist.append((t, cy, h, cx))
        while self.hist and (t - self.hist[0][0]) > self.cfg.history_window_s:
            self.hist.popleft()

        # Compute vertical drop and downward velocity
        history_tuples = [(t_, cy_, h_) for t_, cy_, h_, _ in self.hist]
        drop_fraction, vert_velocity = KinematicsEngine.compute_vertical_drop(
            deque(history_tuples), cy
        )
        self.last_drop_fraction = drop_fraction

        # Estimate horizontal speed
        if len(self.hist) >= 2:
            dt = self.hist[-1][0] - self.hist[0][0]
            vx = (self.hist[-1][3] - self.hist[0][3]) / max(dt, 0.01) if dt > 0.05 else 0.0
        else:
            vx = 0.0

        # Posture classification
        self.current_posture = PostureClassifier.classify(
            aspect_ratio=ratio,
            torso_angle=torso_angle,
            joint_metrics=joint_metrics,
            velocity_x=vx,
        )
        self.posture_hist.append((t, self.current_posture))
        while self.posture_hist and (t - self.posture_hist[0][0]) > 3.0:
            self.posture_hist.popleft()

        # Peak height from history (before collapse): used to detect height shrinkage
        # hist tuples are (t, cy, h, cx)
        peak_h = max((hh for _, _, hh, _ in self.hist), default=h)
        # Height shrinkage: person's box became ≥35% shorter than their historical peak
        # → indicates collapse/fall even when aspect ratio is low (top-down or angled cameras)
        height_shrunk = (peak_h > 60) and (h < peak_h * 0.65)

        # Drop detection flag with temporal persistence — must be before lying check
        if drop_fraction > self.cfg.drop_thr:
            self.recent_drop_t = t

        had_recent_drop = (
            self.recent_drop_t is not None
            and (t - self.recent_drop_t) <= self.cfg.drop_memory_s
        )

        # Determine lying condition based on aspect ratio, torso angle, posture, or height collapse
        upright_torso = torso_angle is not None and torso_angle < 25.0
        wide_enough = ratio > (
            max(self.cfg.aspect_thr, 1.5) if upright_torso else self.cfg.aspect_thr
        )

        on_ground = True if frame_height is None else (y2 >= frame_height * 0.45)

        lying = on_ground and (
            wide_enough
            or (torso_angle is not None and torso_angle > self.cfg.angle_thr)
            or (self.current_posture == PostureType.HORIZONTAL and not upright_torso)
            or (height_shrunk and had_recent_drop)   # fallen and box collapsed vertically
            or (height_shrunk and ratio > 0.70)       # box shrunken + wider than tall-upright
        )

        if lying:
            self.lying_since = self.lying_since or t
            self.last_lying_t = t
        elif self.lying_since is not None:
            # Debounce: only reset lying_since if person stopped lying for > 0.5s
            if (t - (self.last_lying_t or t)) > 0.5:
                self.lying_since = None

        immobility = KinematicsEngine.compute_immobility(deque(history_tuples))

        # Calculate calibrated fall score
        fall_score = self._compute_fall_score(
            drop_fraction=drop_fraction,
            torso_angle=torso_angle,
            aspect_ratio=ratio,
            immobility=immobility,
            had_recent_drop=had_recent_drop,
        )
        self.last_fall_score = fall_score

        event = None

        # State transitions
        if self.state == FallCandidateState.NORMAL:
            # Transition: sudden drop followed by lying down
            if had_recent_drop and lying:
                self.state = FallCandidateState.CANDIDATE
                self.candidate_since = t
            # Posture-based transition: person lying on the ground for >= 0.3s
            # (handles IDs spawned after impact or videos starting with person down)
            elif lying and self.lying_since and (t - self.lying_since >= 0.3):
                self.state = FallCandidateState.CANDIDATE
                self.candidate_since = t

        elif self.state == FallCandidateState.CANDIDATE:
            # Fast confirmation if sudden drop occurred (0.7s), otherwise confirm_s
            req_confirm = min(self.cfg.confirm_s, 0.70) if had_recent_drop else self.cfg.confirm_s

            # Person recovered/stood up before confirmation time
            if not lying and (t - (self.candidate_since or t) > self.cfg.recovery_wait_s):
                self.state = FallCandidateState.NORMAL
            # Person remains horizontal on the ground for required confirmation duration
            elif lying and (
                (self.lying_since and (t - self.lying_since >= req_confirm))
                or (self.candidate_since and (t - self.candidate_since >= req_confirm))
            ):
                self.state = FallCandidateState.FALL
                # Trigger fall event only once per tracked person
                if not self.alerted:
                    event = self._generate_event(
                        t=t,
                        box=box,
                        ratio=ratio,
                        torso_angle=torso_angle,
                        person_conf=person_conf,
                        fall_score=fall_score,
                        drop_fraction=drop_fraction,
                        immobility=immobility,
                    )
                    self.alerted = True
                    self.last_alert_t = t

        elif self.state == FallCandidateState.FALL:
            # Person stands back up (require sustained recovery to avoid posture flicker)
            if not lying and (t - (self.last_lying_t or t)) >= self.cfg.recovery_wait_s:
                self.state = FallCandidateState.NORMAL

        kinematics = KinematicFeatures(
            timestamp=t,
            bbox=box,
            width=w,
            height=h,
            aspect_ratio=ratio,
            centroid_y=cy,
            torso_angle=torso_angle,
            drop_fraction=drop_fraction,
            vertical_velocity=vert_velocity,
            is_horizontal=lying,
            posture=self.current_posture,
            immobility_score=immobility,
        )

        return kinematics, event

    def _compute_fall_score(
        self,
        drop_fraction: float,
        torso_angle: Optional[float],
        aspect_ratio: float,
        immobility: float,
        had_recent_drop: bool,
    ) -> float:
        """
        Calculates an objective fall confidence score in [0.0, 1.0].
        Distinct from the YOLO person detection score.
        """
        # Velocity score (0 to 1)
        velocity_score = min(1.0, drop_fraction / max(self.cfg.drop_thr, 0.01))
        if not had_recent_drop and drop_fraction < (self.cfg.drop_thr * 0.5):
            velocity_score *= 0.3

        # Posture score (0 to 1)
        if torso_angle is not None:
            posture_score = min(1.0, max(0.0, (torso_angle - 25.0) / 45.0))
        else:
            posture_score = min(1.0, max(0.0, (aspect_ratio - 0.7) / 0.8))

        # Immobility score (0 to 1)
        immobility_score = immobility

        score = (
            self.cfg.weight_velocity * velocity_score
            + self.cfg.weight_posture * posture_score
            + self.cfg.weight_immobility * immobility_score
        )
        return float(np.clip(score, 0.0, 1.0))

    def _generate_event(
        self,
        t: float,
        box: List[int],
        ratio: float,
        torso_angle: Optional[float],
        person_conf: float,
        fall_score: float,
        drop_fraction: float,
        immobility: float,
    ) -> FallDetectionEvent:
        """Generates a structured incident event for downstream LLM analysis."""
        event_id = f"FALL-ID{self.track_id}-{int(t*10):05d}"
        
        # Previous posture from 1.5s prior
        prev_postures = [p.value for t_, p in self.posture_hist if (t - t_) > 0.8]
        prev_p = prev_postures[0] if prev_postures else "standing"
        posture_trans = f"{prev_p}_to_horizontal"

        ground_duration = (t - self.lying_since) if self.lying_since else self.cfg.confirm_s

        supporting_evidence = []
        if drop_fraction > self.cfg.drop_thr:
            supporting_evidence.append(
                f"Significant vertical displacement ({drop_fraction:.2f}x height)"
            )
        if torso_angle is not None and torso_angle > self.cfg.angle_thr:
            supporting_evidence.append(
                f"Torso inclination angle reached {torso_angle:.1f}° (horizontal)"
            )
        if ratio > self.cfg.aspect_thr:
            supporting_evidence.append(
                f"Bounding box aspect ratio expanded to {ratio:.2f} (ground profile)"
            )
        if immobility > 0.6:
            supporting_evidence.append(
                f"Sustained post-drop inactivity detected ({ground_duration:.1f}s on ground)"
            )

        # Uncertainty: higher if angle was occluded or fall score is moderate
        uncertainty = 1.0 - fall_score
        if torso_angle is None:
            uncertainty = min(1.0, uncertainty + 0.20)

        return FallDetectionEvent(
            event_id=event_id,
            track_id=self.track_id,
            timestamp_video=round(t, 2),
            fall_score=round(fall_score, 2),
            person_detection_conf=round(person_conf, 2),
            current_posture=self.current_posture.value,
            previous_posture=prev_p,
            posture_transition=posture_trans,
            vertical_displacement_ratio=round(drop_fraction, 2),
            ground_position_duration=round(ground_duration, 1),
            torso_angle=round(torso_angle, 1) if torso_angle is not None else None,
            aspect_ratio=round(ratio, 2),
            movement_after_event="minimal" if immobility > 0.5 else "active",
            uncertainty_score=round(uncertainty, 2),
            supporting_evidence=supporting_evidence,
            raw_telemetry={
                "immobility_score": round(immobility, 2),
                "bbox": box,
            },
        )
