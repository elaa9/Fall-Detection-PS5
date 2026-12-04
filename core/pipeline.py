"""
Video Processing Pipeline.
Combines YOLO, ByteTrack, MediaPipe Pose, Kinematics State Machine, and Async LLM Dispatcher.
"""

import math
from typing import Callable, Dict, List, Optional, Tuple, Any
import cv2
import numpy as np

from core.config import UIColors, VisionConfig, TemporalConfig
from core.telemetry import FallCandidateState, FallDetectionEvent, PostureType
from reasoning.async_worker import AsyncIncidentAnalyst
from temporal.track_manager import TrackManager
from vision.detector import PersonDetector
from vision.pose import PoseEstimator


class VideoProcessingPipeline:
    """Orchestrates real-time video processing, detection, tracking, and fall analysis."""

    def __init__(
        self,
        detector: PersonDetector,
        pose_estimator: PoseEstimator,
        track_manager: TrackManager,
        analyst: AsyncIncidentAnalyst,
        colors: Optional[UIColors] = None,
    ):
        self.detector = detector
        self.pose = pose_estimator
        self.manager = track_manager
        self.analyst = analyst
        self.colors = colors or UIColors()

    def process_frame(
        self,
        frame: np.ndarray,
        t: float,
        conf_thr: float,
        use_pose: bool = True,
        enable_posture_only: bool = True,
    ) -> Tuple[np.ndarray, bool, List[FallDetectionEvent], Dict[str, Any]]:
        """
        Processes a single video frame.
        
        Args:
            frame: BGR video frame.
            t: Video timestamp in seconds.
            conf_thr: YOLO person detection confidence threshold.
            use_pose: Whether MediaPipe pose estimation is active.
            enable_posture_only: Enable scene-level posture-only fallback.
            
        Returns:
            Tuple of:
            - Annotated BGR frame
            - any_fall_active (bool)
            - new_events (list of FallDetectionEvent)
            - frame_stats (dict with person count, active states)
        """
        detections = self.detector.track(frame, conf=conf_thr, persist=True)

        any_fall = False
        any_lying = False
        new_events: List[FallDetectionEvent] = []
        person_count = 0

        for det in detections:
            person_count += 1
            x1, y1, x2, y2 = det.bbox
            w, h = det.width, det.height
            ratio = det.aspect_ratio
            tid = det.track_id

            if tid is not None:
                # MediaPipe Pose keypoint extraction on cropped person bounding box
                torso_angle = None
                joint_metrics = None
                if use_pose and self.pose.is_available:
                    torso_angle, _, joint_metrics = self.pose.estimate(frame, det.bbox)

                # Update track state machine
                kinematics, event = self.manager.update_track(
                    tid=tid,
                    t=t,
                    box=det.bbox,
                    torso_angle=torso_angle,
                    person_conf=det.confidence,
                    joint_metrics=joint_metrics,
                    frame_height=frame.shape[0],
                )

                if kinematics.is_horizontal:
                    any_lying = True
                # Also flag as lying when box height shrank after a recent drop
                # (handles top-down cameras where lying ratio < aspect_thr)
                elif self.manager.states[tid].recent_drop_t is not None and (
                    t - self.manager.states[tid].recent_drop_t
                ) <= 3.0:
                    track_hist = self.manager.states[tid].hist
                    if track_hist:
                        peak_h = max(hh for _, _, hh, _ in track_hist)
                        if peak_h > 60 and kinematics.height < peak_h * 0.65:
                            any_lying = True

                # Check if this track triggered a new fall event
                if event is not None:
                    new_events.append(event)
                    self.analyst.submit_event(event)

                st_state = self.manager.states[tid].state
                if st_state == FallCandidateState.FALL:
                    any_fall = True

                # Choose visualization color based on state
                color = {
                    FallCandidateState.NORMAL: self.colors.NORMAL_BGR,
                    FallCandidateState.CANDIDATE: self.colors.CANDIDATE_BGR,
                    FallCandidateState.FALL: self.colors.FALL_BGR,
                }.get(st_state, self.colors.NORMAL_BGR)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Overlay label with ID, state, posture, aspect ratio and torso angle
                posture_label = kinematics.posture.value.upper()
                label = f"ID{tid} {st_state.value} [{posture_label}] r={ratio:.2f}"
                if torso_angle is not None:
                    label += f" a={torso_angle:.0f}°"
                if kinematics.drop_fraction > 0.15:
                    label += f" d={kinematics.drop_fraction:.2f}"

                # Text background banner for readability
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                cv2.rectangle(frame, (x1, max(y1 - lh - 8, 0)), (x1 + lw + 4, max(y1, lh + 8)), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 2, max(y1 - 4, lh + 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    2,
                )
            else:
                # Untracked person box (provisional YOLO detection): require higher confidence
                # and ground-level position so background objects never trigger false falls
                is_box_lying = (
                    det.confidence >= 0.35
                    and ratio > self.manager.cfg.aspect_thr
                    and y2 >= frame.shape[0] * 0.50
                )
                if is_box_lying:
                    any_lying = True
                color = self.colors.CANDIDATE_BGR if is_box_lying else self.colors.UNTRACKED_BGR
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"Person conf={det.confidence:.2f} r={ratio:.2f} (untracked)",
                    (x1, max(y1 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )

        # Scene-level fallback evaluation
        scene_event = self.manager.check_scene_fallback(
            t=t,
            any_lying_detected=any_lying,
            enable_posture_only=enable_posture_only,
        )
        if scene_event is not None:
            any_fall = True
            new_events.append(scene_event)
            self.analyst.submit_event(scene_event)

        # Keep warning active as long as any person remains on the floor after an alert
        if (self.manager.scene_alerted and any_lying) or any_fall:
            any_fall = True
            cv2.rectangle(
                frame,
                (0, 0),
                (frame.shape[1] - 1, frame.shape[0] - 1),
                self.colors.FALL_BGR,
                8,
            )

        stats = {
            "person_count": person_count,
            "any_fall": any_fall,
            "any_lying": any_lying,
            "active_tracks": len(self.manager.states),
        }

        return frame, any_fall, new_events, stats
