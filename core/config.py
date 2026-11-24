"""
Centralized Configuration for Fall Detection & Tracking System.
Maintains parameters for YOLO, ByteTrack, MediaPipe, Temporal State Machine, and Ollama.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class VisionConfig:
    """Configuration for Computer Vision components."""
    # YOLO Settings
    default_model: str = "yolo11n.pt"
    available_models: List[str] = field(
        default_factory=lambda: ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"]
    )
    conf_threshold: float = 0.15  # Low threshold needed for detecting people on the ground
    iou_threshold: float = 0.45
    person_class_id: int = 0
    tracker_config: str = "bytetrack.yaml"

    # MediaPipe Pose Settings
    use_pose: bool = True
    pose_model_complexity: int = 1
    pose_min_detection_confidence: float = 0.5
    pose_min_tracking_confidence: float = 0.5
    pose_padding_ratio: float = 0.15  # Context margin around bounding box for pose extraction
    keypoint_visibility_threshold: float = 0.20

    # Video Processing
    default_stride: int = 1
    default_crop_mode: str = "Auto (détecte URFD)"


@dataclass
class TemporalConfig:
    """Thresholds and timing parameters for temporal fall detection."""
    # Kinematic thresholds
    aspect_thr: float = 1.10  # Bounding box width / height > 1.10 indicates horizontal body
    angle_thr: float = 50.0   # Torso inclination > 50 deg indicates horizontal body
    drop_thr: float = 0.20    # Centroid drop fraction > 0.20 x height in window
    
    # Timing windows (seconds)
    history_window_s: float = 2.0     # Temporal history window to detect fall kinematics
    drop_memory_s: float = 2.0        # Validity of a sudden drop flag
    recovery_wait_s: float = 0.8      # Time threshold to clear candidate if person stands up
    confirm_s: float = 0.80           # Sustained horizontal posture time to confirm a fall
    lying_long_s: float = 1.50        # Scene posture-only alert fallback threshold
    cooldown_s: float = 8.0           # Cooldown before triggering a duplicate alert for same ID

    # Fall score weights
    weight_velocity: float = 0.40
    weight_posture: float = 0.35
    weight_immobility: float = 0.25


@dataclass
class OllamaConfig:
    """Configuration for local Ollama LLM integration."""
    base_url: str = "http://localhost:11434"
    api_timeout_s: float = 12.0
    preferred_models: List[str] = field(
        default_factory=lambda: [
            "qwen3.5:latest",
            "qwen3.5",
            "qwen2.5:latest",
            "qwen2.5:7b",
            "qwen2.5:3.5b",
            "qwen2.5:3b",
            "qwen2.5:1.5b",
            "qwen:latest",
        ]
    )
    fallback_model: str = "qwen2.5:latest"
    temperature: float = 0.2  # Low temperature for factual, grounded reasoning
    max_tokens: int = 350
    enabled: bool = True


@dataclass
class UIColors:
    """Color palette (BGR for OpenCV, Hex for Streamlit)."""
    NORMAL_BGR: Tuple[int, int, int] = (0, 200, 0)       # Green
    CANDIDATE_BGR: Tuple[int, int, int] = (0, 165, 255)  # Orange
    FALL_BGR: Tuple[int, int, int] = (0, 0, 255)         # Red
    UNTRACKED_BGR: Tuple[int, int, int] = (180, 180, 180)# Gray
    SKELETON_BGR: Tuple[int, int, int] = (255, 200, 0)   # Cyan/Yellow
