"""
YOLO Person Detection and ByteTrack Integration.
Encapsulates person detection and multi-object tracking.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)


class PersonDetection:
    """Represents a single detected person candidate."""
    def __init__(
        self,
        bbox: List[int],
        confidence: float,
        track_id: Optional[int] = None,
        class_id: int = 0,
    ):
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.confidence = float(confidence)  # YOLO confidence score for class 'person'
        self.track_id = int(track_id) if track_id is not None else None
        self.class_id = class_id

    @property
    def width(self) -> float:
        return max(float(self.bbox[2] - self.bbox[0]), 1.0)

    @property
    def height(self) -> float:
        return max(float(self.bbox[3] - self.bbox[1]), 1.0)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def centroid(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)


class PersonDetector:
    """YOLO detector with integrated ByteTrack tracking."""

    _models: Dict[str, YOLO] = {}

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf_threshold: float = 0.15,
        tracker_config: str = "bytetrack.yaml",
    ):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.tracker_config = tracker_config
        self.model = self._get_or_load_model(model_name)

    @classmethod
    def _get_or_load_model(cls, model_name: str) -> YOLO:
        if model_name not in cls._models:
            logger.info("Loading YOLO model: %s", model_name)
            cls._models[model_name] = YOLO(model_name)
        return cls._models[model_name]

    def set_model(self, model_name: str) -> None:
        if model_name != self.model_name:
            self.model_name = model_name
            self.model = self._get_or_load_model(model_name)

    def track(
        self,
        frame: np.ndarray,
        conf: Optional[float] = None,
        persist: bool = True,
    ) -> List[PersonDetection]:
        """
        Runs YOLO person detection and ByteTrack tracking on a video frame.
        
        Args:
            frame: BGR numpy image.
            conf: Optional override for person detection confidence threshold.
            persist: Keep track history across consecutive frames.
            
        Returns:
            List of PersonDetection instances (with or without track IDs).
        """
        confidence = conf if conf is not None else self.conf_threshold
        try:
            results = self.model.track(
                source=frame,
                conf=confidence,
                persist=persist,
                classes=[0],  # Class 0: Person only
                tracker=self.tracker_config,
                verbose=False,
            )
        except Exception as e:
            logger.error("Error during YOLO tracking inference: %s", e)
            return []

        if not results or len(results) == 0:
            return []

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else [1.0] * len(boxes_xyxy)
        has_ids = res.boxes.id is not None
        ids = res.boxes.id.cpu().numpy().astype(int) if has_ids else [None] * len(boxes_xyxy)

        detections = []
        for box, score, tid in zip(boxes_xyxy, confs, ids):
            x1, y1, x2, y2 = [int(v) for v in box]
            detections.append(
                PersonDetection(
                    bbox=[x1, y1, x2, y2],
                    confidence=score,
                    track_id=int(tid) if tid is not None else None,
                )
            )

        return detections
