"""
Kinematic Calculations for Visual Movement & Fall Analysis.
Computes speeds, accelerations, aspect ratios, and immobility metrics.
"""

from typing import Deque, List, Optional, Tuple
import numpy as np


class KinematicsEngine:
    """Calculates spatial and temporal kinematic properties for a tracked entity."""

    @staticmethod
    def calculate_aspect_ratio(box: List[int]) -> float:
        """Returns width / height ratio. High ratio (> 1.0) implies horizontal posture."""
        w = max(box[2] - box[0], 1)
        h = max(box[3] - box[1], 1)
        return float(w) / float(h)

    @staticmethod
    def calculate_centroid(box: List[int]) -> Tuple[float, float]:
        """Returns (cx, cy) in pixels."""
        return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

    @staticmethod
    def compute_vertical_drop(
        history: Deque[Tuple[float, float, float]],
        current_cy: float,
    ) -> Tuple[float, float]:
        """
        Calculates downward displacement and velocity over the sliding window.
        
        Args:
            history: Deque of (timestamp, centroid_y, height)
            current_cy: Current vertical centroid
            
        Returns:
            Tuple of:
            - drop_fraction: (cy - min_cy) / max_h
            - vertical_velocity: downward velocity (fraction of body height / sec)
        """
        if not history:
            return 0.0, 0.0

        min_cy = min(c for _, c, _ in history)
        max_h = max(hh for _, _, hh in history)
        
        drop_fraction = max(0.0, (current_cy - min_cy) / max(max_h, 1.0))

        # Vertical velocity estimation over recent window
        dt = history[-1][0] - history[0][0]
        if dt > 0.05:
            d_cy = (history[-1][1] - history[0][1]) / max(max_h, 1.0)
            velocity = d_cy / dt
        else:
            velocity = 0.0

        return float(drop_fraction), float(velocity)

    @staticmethod
    def compute_immobility(
        history: Deque[Tuple[float, float, float]],
        min_duration_s: float = 1.0,
    ) -> float:
        """
        Measures stability / lack of motion over recent window.
        Returns a score in [0.0, 1.0], where 1.0 means completely motionless.
        """
        if len(history) < 3:
            return 0.0

        t_span = history[-1][0] - history[0][0]
        if t_span < min_duration_s:
            return 0.0

        cys = [c for _, c, _ in history]
        heights = [h for _, _, h in history]
        avg_h = max(np.mean(heights), 1.0)

        # Standard deviation of vertical movement normalized by body height
        std_cy = np.std(cys) / avg_h
        # If std_cy < 0.03 (very little movement), immobility is high
        immobility = max(0.0, min(1.0, 1.0 - (std_cy / 0.08)))
        return float(immobility)
