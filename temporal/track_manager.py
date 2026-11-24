"""
Track Manager & Multi-Person State Orchestrator.
Maintains states for all tracked individuals and executes ID-switch spatial-temporal recovery.
"""

from typing import Any, Dict, List, Optional, Tuple
from core.config import TemporalConfig
from core.telemetry import (
    FallCandidateState,
    FallDetectionEvent,
    KinematicFeatures,
)
from temporal.state_machine import TrackState


class TrackManager:
    """Orchestrates individual TrackState instances and performs track recovery."""

    def __init__(self, config: Optional[TemporalConfig] = None):
        self.cfg = config or TemporalConfig()
        self.states: Dict[int, TrackState] = {}
        
        # Scene-level fallback variables
        self.scene_lying_since: Optional[float] = None
        self.scene_last_lying_t: float = 0.0
        self.scene_alerted: bool = False

    def reset(self):
        self.states.clear()
        self.scene_lying_since = None
        self.scene_last_lying_t = 0.0
        self.scene_alerted = False

    def update_track(
        self,
        tid: int,
        t: float,
        box: List[int],
        torso_angle: Optional[float],
        person_conf: float = 1.0,
        joint_metrics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[KinematicFeatures, Optional[FallDetectionEvent]]:
        """
        Updates or creates a TrackState for a given ByteTrack ID with ID-switch recovery.
        """
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        w = max(box[2] - box[0], 1.0)
        h = max(box[3] - box[1], 1.0)

        # ID Switch Recovery Heuristic:
        # If this ID is newly observed, check if it matches an existing candidate or fallen track
        # that was recently lost due to impact occlusion or rapid posture shift.
        if tid not in self.states:
            new_state = TrackState(track_id=tid, config=self.cfg)
            for old_id, old_st in list(self.states.items()):
                if old_id != tid and (
                    old_st.state in (FallCandidateState.CANDIDATE, FallCandidateState.FALL)
                    or (old_st.recent_drop_t and (t - old_st.recent_drop_t) <= 2.5)
                ):
                    if old_st.hist:
                        last_t, last_cy, old_h, last_cx = old_st.hist[-1]
                        # Use max(h, old_h) to account for full body height before collapse
                        spatial_match = (
                            abs(cx - last_cx) < max(w, 220.0)
                            and abs(cy - last_cy) < max(h, old_h) * 2.2
                        )
                        if (t - last_t <= 2.0) and spatial_match:
                            # Inherit recent critical state
                            new_state.recent_drop_t = old_st.recent_drop_t or t
                            new_state.state = old_st.state
                            new_state.candidate_since = old_st.candidate_since
                            new_state.lying_since = old_st.lying_since or t
                            new_state.hist = old_st.hist.copy()
                            break
            self.states[tid] = new_state

        track_state = self.states[tid]
        return track_state.update(
            t=t,
            box=box,
            torso_angle=torso_angle,
            person_conf=person_conf,
            joint_metrics=joint_metrics,
        )

    def check_scene_fallback(
        self,
        t: float,
        any_lying_detected: bool,
        enable_posture_only: bool = True,
    ) -> Optional[FallDetectionEvent]:
        """
        Fallback logic for unassigned detections: alerts if anyone remains motionless
        on the floor for >= lying_long_s, even if tracking ID was lost.
        """
        if any_lying_detected:
            if self.scene_lying_since is None:
                self.scene_lying_since = t
            self.scene_last_lying_t = t
        elif self.scene_lying_since is not None and (t - self.scene_last_lying_t > 1.2):
            self.scene_lying_since = None
            self.scene_alerted = False

        if (
            enable_posture_only
            and self.scene_lying_since is not None
            and (t - self.scene_lying_since >= self.cfg.lying_long_s)
        ):
            if not self.scene_alerted:
                self.scene_alerted = True
                return FallDetectionEvent(
                    event_id=f"FALL-SCENE-{int(t*10):05d}",
                    track_id=-1,
                    timestamp_video=round(t, 2),
                    fall_score=0.85,
                    person_detection_conf=0.75,
                    current_posture="horizontal_lying",
                    previous_posture="unknown",
                    posture_transition="untracked_prolonged_horizontal",
                    vertical_displacement_ratio=0.0,
                    ground_position_duration=round(t - self.scene_lying_since, 1),
                    torso_angle=None,
                    aspect_ratio=1.4,
                    movement_after_event="minimal",
                    uncertainty_score=0.30,
                    supporting_evidence=[
                        f"Person maintained prolonged ground-level horizontal posture ({t - self.scene_lying_since:.1f}s)"
                    ],
                )
        return None

    def flush_pending_candidates(self, t: float) -> List[FallDetectionEvent]:
        """
        Promotes any candidate that remained horizontal at sequence end to confirmed fall.
        """
        confirmed = []
        for tid, st_ in self.states.items():
            if st_.state == FallCandidateState.CANDIDATE and not st_.alerted:
                st_.state = FallCandidateState.FALL
                st_.alerted = True
                ev = st_._generate_event(
                    t=t,
                    box=st_.last_box or [0, 0, 100, 100],
                    ratio=st_.last_ratio or 1.5,
                    torso_angle=st_.last_torso_angle,
                    person_conf=st_.last_person_conf,
                    fall_score=max(st_.last_fall_score, 0.85),
                    drop_fraction=st_.last_drop_fraction or 0.35,
                    immobility=0.8,
                )
                confirmed.append(ev)
        return confirmed
