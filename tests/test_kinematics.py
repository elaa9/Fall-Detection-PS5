"""Tests for Kinematics Engine."""
from collections import deque
from vision.kinematics import KinematicsEngine


def test_aspect_ratio():
    # Standing person: width 60, height 180 -> aspect ratio 0.33
    standing_box = [100, 100, 160, 280]
    r_stand = KinematicsEngine.calculate_aspect_ratio(standing_box)
    assert r_stand < 0.5, f"Expected < 0.5, got {r_stand}"

    # Lying person: width 200, height 70 -> aspect ratio 2.85
    lying_box = [100, 200, 300, 270]
    r_lie = KinematicsEngine.calculate_aspect_ratio(lying_box)
    assert r_lie > 1.2, f"Expected > 1.2, got {r_lie}"


def test_vertical_drop():
    history = deque([
        (0.0, 100.0, 200.0),  # t=0, cy=100, h=200
        (0.5, 150.0, 180.0),  # t=0.5, cy=150
        (1.0, 220.0, 150.0),  # t=1.0, cy=220 (dropped 120px)
    ])
    drop_fraction, velocity = KinematicsEngine.compute_vertical_drop(history, 220.0)
    # min_cy = 100, current_cy = 220, max_h = 200 -> drop_fraction = 120 / 200 = 0.60
    assert abs(drop_fraction - 0.60) < 1e-3, f"Expected 0.60, got {drop_fraction}"
    assert velocity > 0.0, f"Expected positive downward velocity, got {velocity}"


def test_immobility():
    # Person motionless on the floor for 1.5 seconds
    motionless_history = deque([
        (0.0, 250.0, 80.0),
        (0.5, 250.5, 80.0),
        (1.0, 250.0, 79.5),
        (1.5, 250.2, 80.0),
    ])
    immobility = KinematicsEngine.compute_immobility(motionless_history, min_duration_s=1.0)
    assert immobility > 0.8, f"Expected high immobility > 0.8, got {immobility}"


if __name__ == "__main__":
    test_aspect_ratio()
    test_vertical_drop()
    test_immobility()
    print("All kinematics tests passed!")
