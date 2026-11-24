"""
Posture Classification Module.
Differentiates between walking, standing, sitting, bending, kneeling, and lying down.
"""

from typing import Any, Dict, Optional
from core.telemetry import PostureType


class PostureClassifier:
    """Classifies instant human posture using aspect ratio, joint angles, and relative heights."""

    @staticmethod
    def classify(
        aspect_ratio: float,
        torso_angle: Optional[float],
        joint_metrics: Optional[Dict[str, Any]] = None,
        velocity_x: float = 0.0,
    ) -> PostureType:
        """
        Classifies human posture based on geometric and kinematic features.
        
        Args:
            aspect_ratio: Bounding box width / height.
            torso_angle: Torso inclination from vertical in degrees (0=upright, 90=lying).
            joint_metrics: Optional dictionary containing head_y, hip_y, knee_angle.
            velocity_x: Horizontal movement speed.
            
        Returns:
            PostureType enum.
        """
        knee_angle = joint_metrics.get("knee_angle") if joint_metrics else None
        head_y = joint_metrics.get("head_y") if joint_metrics else None
        hip_y = joint_metrics.get("hip_y") if joint_metrics else None

        # 1. Horizontal / Lying Down
        # Significant aspect ratio OR torso tilted > 55 degrees
        # OR aspect ratio > 0.70 AND head/hip close (flattened body from side view)
        if aspect_ratio >= 1.15 or (torso_angle is not None and torso_angle >= 55.0):
            return PostureType.HORIZONTAL

        # 2. Bending / Leaning forward
        # Torso tilted between 35 and 60 degrees, but aspect ratio not yet fully horizontal,
        # or head position noticeably lowered towards hip level
        if torso_angle is not None and 35.0 <= torso_angle < 55.0:
            if head_y is not None and hip_y is not None and abs(head_y - hip_y) < 40:
                return PostureType.BENDING
            return PostureType.BENDING

        # 3. Sitting
        # Upright torso, aspect ratio slightly wider than standing (0.6 - 1.1),
        # knee angle around 90-110 degrees
        if knee_angle is not None and 70.0 <= knee_angle <= 125.0:
            if torso_angle is None or torso_angle < 35.0:
                return PostureType.SITTING

        # Aspect ratio fallback for sitting when knee keypoints are occluded (0.75 - 1.10 and upright)
        if 0.75 <= aspect_ratio < 1.15 and (torso_angle is None or torso_angle < 30.0):
            return PostureType.SITTING

        # 4. Kneeling
        # Torso upright, but body height is compressed and knees close to floor
        if knee_angle is not None and knee_angle < 70.0 and (torso_angle is None or torso_angle < 30.0):
            return PostureType.KNEELING

        # 5. Upright: Walking vs Standing
        if torso_angle is None or torso_angle < 35.0:
            if abs(velocity_x) > 30.0:  # Noticeable horizontal translation
                return PostureType.WALKING
            return PostureType.STANDING

        return PostureType.UNKNOWN
