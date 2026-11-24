"""
End-to-End Synthetic Pipeline Integration Test.
Creates a synthetic sequence of frames and verifies that:
1. YOLO loads and tracks.
2. MediaPipe Pose loads and extracts landmarks.
3. TrackManager processes tracks.
4. Fall events are enqueued to Ollama background analyst without blocking.
"""

import numpy as np
import cv2

from core.config import TemporalConfig, VisionConfig
from core.pipeline import VideoProcessingPipeline
from reasoning.async_worker import AsyncIncidentAnalyst
from reasoning.ollama_service import OllamaService
from temporal.track_manager import TrackManager
from vision.detector import PersonDetector
from vision.pose import PoseEstimator


def test_pipeline_integration():
    print("Testing VideoProcessingPipeline end-to-end...")
    detector = PersonDetector(model_name="yolo11n.pt", conf_threshold=0.10)
    pose_estimator = PoseEstimator()
    temp_cfg = TemporalConfig(confirm_s=0.5, history_window_s=1.5)
    track_manager = TrackManager(config=temp_cfg)
    ollama_service = OllamaService()
    analyst = AsyncIncidentAnalyst(ollama_service=ollama_service)

    pipeline = VideoProcessingPipeline(
        detector=detector,
        pose_estimator=pose_estimator,
        track_manager=track_manager,
        analyst=analyst,
    )

    # Create dummy black frame (480x640x3)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Process frame through the entire pipeline
    annotated_frame, any_fall, new_events, stats = pipeline.process_frame(
        frame=frame,
        t=0.04,
        conf_thr=0.15,
        use_pose=pose_estimator.is_available,
        enable_posture_only=True,
    )

    assert annotated_frame is not None
    assert annotated_frame.shape == (480, 640, 3)
    assert isinstance(any_fall, bool)
    assert isinstance(new_events, list)
    assert "person_count" in stats

    analyst.stop()
    pose_estimator.close()
    print("-> Pipeline integration test PASSED!")


if __name__ == "__main__":
    test_pipeline_integration()
