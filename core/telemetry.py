"""
Structured Telemetry and Event Schemas.
Enforces strict typing between Vision, Temporal Logic, Ollama Reasoning, and UI.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
import json
from typing import Any, Dict, List, Optional


class PostureType(str, Enum):
    """Fine-grained human body postures."""
    STANDING = "standing"
    WALKING = "walking"
    SITTING = "sitting"
    BENDING = "bending"
    KNEELING = "kneeling"
    HORIZONTAL = "horizontal_lying"
    UNKNOWN = "unknown"


class FallCandidateState(str, Enum):
    """State of a tracked subject in the temporal state machine."""
    NORMAL = "NORMAL"
    CANDIDATE = "CANDIDAT"
    FALL = "CHUTE"
    RECOVERED = "RELEVE"


@dataclass
class KinematicFeatures:
    """Instantaneous and windowed kinematic metrics for a tracked person."""
    timestamp: float
    bbox: List[int]                     # [x1, y1, x2, y2]
    width: float
    height: float
    aspect_ratio: float                # width / height (> 1.0 indicates horizontal)
    centroid_y: float                  # vertical center in pixels
    torso_angle: Optional[float]       # inclination degrees from vertical (0=standing, 90=lying)
    drop_fraction: float               # (cy - min_cy) / max_h in temporal window
    vertical_velocity: float           # pixels per second or normalized height/s
    is_horizontal: bool                # whether aspect ratio or angle indicates lying down
    posture: PostureType = PostureType.UNKNOWN
    head_y: Optional[float] = None
    hip_y: Optional[float] = None
    knee_angle: Optional[float] = None
    immobility_score: float = 0.0      # measure of stability on the ground

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["posture"] = self.posture.value
        return d


@dataclass
class FallDetectionEvent:
    """Structured incident payload emitted when a fall is detected."""
    event_id: str
    track_id: int
    timestamp_video: float
    timestamp_wall: str = field(default_factory=lambda: datetime.now().isoformat())
    event_type: str = "potential_fall"
    fall_score: float = 0.0             # Computer vision confidence (0.0 to 1.0)
    person_detection_conf: float = 0.0  # YOLO confidence for person class
    current_posture: str = "horizontal_lying"
    previous_posture: str = "standing"
    posture_transition: str = "standing_to_horizontal"
    vertical_displacement_ratio: float = 0.0
    ground_position_duration: float = 0.0
    torso_angle: Optional[float] = None
    aspect_ratio: float = 0.0
    movement_after_event: str = "minimal"
    uncertainty_score: float = 0.10     # 0.0 (high certainty) to 1.0 (uncertain)
    supporting_evidence: List[str] = field(default_factory=list)
    raw_telemetry: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class LLMIncidentAnalysis:
    """Structured response produced by Qwen 3.5 via Ollama."""
    event_id: str
    track_id: int
    classification: str                 # "confirmed_fall", "possible_fall", "controlled_lying", "normal_activity"
    risk_level: str                     # "low", "medium", "high", "critical"
    fall_probability_assessed: float    # 0.0 - 1.0 as interpreted by LLM
    reasoning: str                      # Grounded narrative of what kinematics indicate
    alternative_explanations: List[str] # e.g. ["intentional floor exercise", "bending down to pick object"]
    recommended_action: str             # Actionable protocol for caregivers
    requires_human_verification: bool   # Flag whether staff must inspect
    model_name: str = "qwen3.5"
    inference_duration_s: float = 0.0
    raw_llm_response: str = ""
    status: str = "COMPLETED"           # "COMPLETED", "FALLBACK", "ERROR"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
