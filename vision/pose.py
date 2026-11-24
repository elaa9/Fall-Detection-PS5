"""
MediaPipe Pose Landmarker Wrapper.
Extracts 33 anatomical keypoints on detected person bounding boxes.
Calculates torso inclination, leg angles, and handles occlusions.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    import mediapipe as mp
    MP_POSE = mp.solutions.pose
    MP_DRAWING = mp.solutions.drawing_utils
    MP_DRAWING_STYLES = mp.solutions.drawing_styles
except Exception:
    mp = None
    MP_POSE = None
    MP_DRAWING = None
    MP_DRAWING_STYLES = None


class PoseEstimator:
    """Estimates human body keypoints and posture metrics using MediaPipe Pose."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        padding_ratio: float = 0.15,
        visibility_threshold: float = 0.20,
    ):
        self.padding_ratio = padding_ratio
        self.visibility_threshold = visibility_threshold
        self.is_available = MP_POSE is not None
        self.pose = (
            MP_POSE.Pose(
                static_image_mode=True,
                model_complexity=model_complexity,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            if self.is_available
            else None
        )

    def close(self):
        if self.pose:
            self.pose.close()

    def estimate(
        self,
        frame: np.ndarray,
        bbox: List[int],
    ) -> Tuple[Optional[float], Optional[Any], Optional[Dict[str, Any]]]:
        """
        Extracts pose keypoints from the cropped person bounding box.
        
        Args:
            frame: Full BGR video frame.
            bbox: [x1, y1, x2, y2]
            
        Returns:
            Tuple of:
            - torso_angle (degrees, or None if keypoints occluded)
            - raw pose_landmarks
            - additional metrics dict (knee_angle, hip_y, head_y)
        """
        if not self.is_available or self.pose is None:
            return None, None, None

        x1, y1, x2, y2 = bbox
        w = max(x2 - x1, 1)
        h = max(y2 - y1, 1)

        # Apply context padding around the person bounding box
        pad_w = int(self.padding_ratio * w)
        pad_h = int(self.padding_ratio * h)

        crop_y1 = max(y1 - pad_h, 0)
        crop_y2 = min(y2 + pad_h, frame.shape[0])
        crop_x1 = max(x1 - pad_w, 0)
        crop_x2 = min(x2 + pad_w, frame.shape[1])

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
            return None, None, None

        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb_crop)

        if not result or not result.pose_landmarks:
            return None, None, None

        landmarks = result.pose_landmarks.landmark
        ch, cw = crop.shape[:2]

        torso_angle = self._calculate_torso_angle(landmarks, cw, ch)
        metrics = self._calculate_joint_metrics(landmarks, cw, ch, crop_y1)

        # Render landmarks onto the crop directly for visual feedback
        if MP_DRAWING and MP_POSE:
            MP_DRAWING.draw_landmarks(
                crop,
                result.pose_landmarks,
                MP_POSE.POSE_CONNECTIONS,
            )

        return torso_angle, result.pose_landmarks, metrics

    def _calculate_torso_angle(
        self,
        landmarks: List[Any],
        w: int,
        h: int,
    ) -> Optional[float]:
        """
        Calculates torso inclination angle in degrees relative to vertical (0=vertical, 90=horizontal).
        Tolerates partial occlusion of one shoulder or hip when person is on the floor.
        """
        L = MP_POSE.PoseLandmark
        left_sh, right_sh = landmarks[L.LEFT_SHOULDER], landmarks[L.RIGHT_SHOULDER]
        left_hip, right_hip = landmarks[L.LEFT_HIP], landmarks[L.RIGHT_HIP]

        sh_pts = [p for p in (left_sh, right_sh) if p.visibility >= self.visibility_threshold]
        hip_pts = [p for p in (left_hip, right_hip) if p.visibility >= self.visibility_threshold]

        if not sh_pts or not hip_pts:
            return None

        sh_x = sum(p.x for p in sh_pts) / len(sh_pts) * w
        sh_y = sum(p.y for p in sh_pts) / len(sh_pts) * h
        hip_x = sum(p.x for p in hip_pts) / len(hip_pts) * w
        hip_y = sum(p.y for p in hip_pts) / len(hip_pts) * h

        dx = abs(sh_x - hip_x)
        dy = abs(sh_y - hip_y)
        # 0 deg = vertical spine, 90 deg = completely horizontal spine
        return math.degrees(math.atan2(dx, dy + 1e-6))

    def _calculate_joint_metrics(
        self,
        landmarks: List[Any],
        w: int,
        h: int,
        crop_offset_y: int,
    ) -> Dict[str, Any]:
        """Extracts knee flexion angles, head vertical positions, and hip levels."""
        L = MP_POSE.PoseLandmark
        nose = landmarks[L.NOSE]
        left_hip, right_hip = landmarks[L.LEFT_HIP], landmarks[L.RIGHT_HIP]
        left_knee, right_knee = landmarks[L.LEFT_KNEE], landmarks[L.RIGHT_KNEE]
        left_ankle, right_ankle = landmarks[L.LEFT_ANKLE], landmarks[L.RIGHT_ANKLE]

        head_y = (nose.y * h + crop_offset_y) if nose.visibility >= self.visibility_threshold else None
        
        hip_pts = [p for p in (left_hip, right_hip) if p.visibility >= self.visibility_threshold]
        hip_y = (sum(p.y for p in hip_pts) / len(hip_pts) * h + crop_offset_y) if hip_pts else None

        # Knee angle (hip -> knee -> ankle)
        knee_angle = None
        for hip, knee, ankle in ((left_hip, left_knee, left_ankle), (right_hip, right_knee, right_ankle)):
            if (
                hip.visibility >= self.visibility_threshold
                and knee.visibility >= self.visibility_threshold
                and ankle.visibility >= self.visibility_threshold
            ):
                angle = self._calculate_3point_angle(
                    (hip.x * w, hip.y * h),
                    (knee.x * w, knee.y * h),
                    (ankle.x * w, ankle.y * h),
                )
                knee_angle = angle
                break

        return {
            "head_y": head_y,
            "hip_y": hip_y,
            "knee_angle": knee_angle,
        }

    @staticmethod
    def _calculate_3point_angle(
        a: Tuple[float, float],
        b: Tuple[float, float],
        c: Tuple[float, float],
    ) -> float:
        """Calculates joint angle ABC at vertex B in degrees."""
        ba = np.array([a[0] - b[0], a[1] - b[1]])
        bc = np.array([c[0] - b[0], c[1] - b[1]])
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba < 1e-5 or norm_bc < 1e-5:
            return 180.0
        cosine = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)))
