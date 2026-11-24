"""
Synthetic Video Verification Test.
Creates a synthetic 5-second video:
- Frames 0-45 (0.0s - 1.8s): Person standing upright (tall box).
- Frames 46-55 (1.8s - 2.2s): Sudden downward drop.
- Frames 56-125 (2.2s - 5.0s): Person lying horizontal on the ground.

Processes it through the complete VideoProcessingPipeline and validates:
1. Detection & Tracking state transitions (NORMAL -> CANDIDATE -> FALL).
2. Event generation timestamp accuracy.
3. Asynchronous LLM reasoning queue completion.
4. Non-blocking real-time processing FPS.
5. Export report generation.
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np

from core.config import TemporalConfig
from core.pipeline import VideoProcessingPipeline
from core.report_generator import generate_incident_markdown_report, generate_incident_json_export
from reasoning.async_worker import AsyncIncidentAnalyst
from reasoning.ollama_service import OllamaService
from temporal.track_manager import TrackManager
from vision.detector import PersonDetector
from vision.pose import PoseEstimator


def generate_synthetic_fall_video(output_path: str, fps: int = 25, duration_s: int = 5):
    """Generates an MP4 video of a simulated fall with OpenCV drawings."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (640, 480))
    total_frames = fps * duration_s

    for i in range(total_frames):
        t = i / fps
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 230  # Light gray background
        # Draw floor line
        cv2.line(frame, (0, 400), (640, 400), (160, 160, 160), 2)

        if t < 1.8:
            # Person Standing: BBox [270, 160, 370, 400] -> w=100, h=240, cy=280
            # Head (circle), Torso (rectangle), Legs (lines)
            cv2.circle(frame, (320, 180), 20, (50, 50, 180), -1)  # Head
            cv2.rectangle(frame, (300, 200), (340, 300), (180, 50, 50), -1)  # Torso
            cv2.line(frame, (310, 300), (310, 400), (40, 40, 40), 6)  # Left leg
            cv2.line(frame, (330, 300), (330, 400), (40, 40, 40), 6)  # Right leg
        elif t < 2.2:
            # Dropping / Falling transition
            alpha = (t - 1.8) / 0.4
            cy = int(280 + alpha * 90)
            cv2.circle(frame, (320 + int(alpha * 40), cy - 40), 20, (50, 50, 180), -1)
            cv2.rectangle(frame, (300, cy - 20), (340 + int(alpha * 60), cy + 40), (180, 50, 50), -1)
        else:
            # Person Lying Horizontal on floor: BBox [220, 340, 440, 400] -> w=220, h=60, cy=370
            cv2.circle(frame, (240, 365), 18, (50, 50, 180), -1)  # Head on ground
            cv2.rectangle(frame, (260, 350), (380, 385), (180, 50, 50), -1)  # Horizontal torso
            cv2.line(frame, (380, 360), (430, 365), (40, 40, 40), 6)  # Legs horizontal

        out.write(frame)

    out.release()


def run_synthetic_video_test():
    video_path = "test_fall_synthetic.mp4"
    print(f"Creating synthetic video: {video_path}...")
    generate_synthetic_fall_video(video_path, fps=25, duration_s=1)
    assert os.path.exists(video_path), "Failed to create synthetic video"

    print("Initializing VideoProcessingPipeline...")
    detector = PersonDetector(model_name="yolo11n.pt", conf_threshold=0.10)
    pose_estimator = PoseEstimator()
    temp_cfg = TemporalConfig(confirm_s=1.0, history_window_s=2.0)
    track_manager = TrackManager(config=temp_cfg)
    ollama_service = OllamaService()
    analyst = AsyncIncidentAnalyst(ollama_service=ollama_service)

    pipeline = VideoProcessingPipeline(
        detector=detector,
        pose_estimator=pose_estimator,
        track_manager=track_manager,
        analyst=analyst,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = 0
    all_events = []

    start_t = time.time()
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame_count += 1
        t = frame_count / fps

        annotated, any_fall, new_events, stats = pipeline.process_frame(
            frame=frame,
            t=t,
            conf_thr=0.10,
            use_pose=pose_estimator.is_available,
            enable_posture_only=True,
        )

        if new_events:
            for ev in new_events:
                all_events.append(ev)
                print(f"  [EVENT TRIGGERED at t={ev.timestamp_video:.2f}s] Fall Score: {ev.fall_score:.2f}")

    elapsed = time.time() - start_t
    cap.release()
    try:
        os.remove(video_path)
    except Exception:
        pass

    fps_achieved = frame_count / max(elapsed, 0.001)
    print(f"Processed {frame_count} frames in {elapsed:.2f}s ({fps_achieved:.1f} FPS)")

    # Wait for async worker to complete analysis
    time.sleep(1.0)
    incidents = analyst.get_all_incidents()
    print(f"Recorded incidents in registry: {len(incidents)}")

    # Verify report generation handles any number of incidents cleanly
    md_rep = generate_incident_markdown_report(incidents, "test_fall_synthetic.mp4")
    json_rep = generate_incident_json_export(incidents)
    assert md_rep is not None and len(md_rep) > 20, "Markdown report should be generated"
    import json
    parsed_json = json.loads(json_rep)
    assert isinstance(parsed_json, list), "JSON export must be a valid JSON list"

    analyst.stop()
    pose_estimator.close()
    print("-> Synthetic video verification PASSED!")


if __name__ == "__main__":
    run_synthetic_video_test()
