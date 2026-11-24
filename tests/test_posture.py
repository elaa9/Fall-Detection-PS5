"""Tests for Posture Classifier."""
from core.telemetry import PostureType
from temporal.posture import PostureClassifier


def test_posture_classification():
    # 1. Standing: upright torso, tall bbox
    p_stand = PostureClassifier.classify(aspect_ratio=0.35, torso_angle=12.0)
    assert p_stand == PostureType.STANDING, f"Expected STANDING, got {p_stand}"

    # 2. Walking: upright torso with horizontal translation
    p_walk = PostureClassifier.classify(aspect_ratio=0.40, torso_angle=15.0, velocity_x=45.0)
    assert p_walk == PostureType.WALKING, f"Expected WALKING, got {p_walk}"

    # 3. Horizontal / Lying: wide bbox or high torso angle
    p_lie = PostureClassifier.classify(aspect_ratio=1.60, torso_angle=75.0)
    assert p_lie == PostureType.HORIZONTAL, f"Expected HORIZONTAL, got {p_lie}"

    # 4. Bending: torso angle ~45 deg
    p_bend = PostureClassifier.classify(aspect_ratio=0.65, torso_angle=45.0)
    assert p_bend == PostureType.BENDING, f"Expected BENDING, got {p_bend}"

    # 5. Sitting: knee angle near 90 deg, upright torso
    p_sit = PostureClassifier.classify(
        aspect_ratio=0.85,
        torso_angle=10.0,
        joint_metrics={"knee_angle": 95.0},
    )
    assert p_sit == PostureType.SITTING, f"Expected SITTING, got {p_sit}"


if __name__ == "__main__":
    test_posture_classification()
    print("All posture classification tests passed!")
