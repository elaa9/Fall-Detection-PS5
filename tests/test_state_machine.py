"""Tests for Temporal Fall Detection State Machine."""
from core.config import TemporalConfig
from core.telemetry import FallCandidateState, FallDetectionEvent
from temporal.state_machine import TrackState


def test_fall_state_machine():
    cfg = TemporalConfig(
        aspect_thr=1.15,
        angle_thr=55.0,
        drop_thr=0.25,
        confirm_s=1.0,
        history_window_s=2.0,
    )
    track = TrackState(track_id=1, config=cfg)

    # Step 1: Person is standing upright at t=0.0 to 1.0 (cy=100, h=200)
    for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        box = [100, 50, 160, 250]  # w=60, h=200, cy=150, ratio=0.3
        kin, ev = track.update(t=t, box=box, torso_angle=10.0, person_conf=0.92)
        assert track.state == FallCandidateState.NORMAL
        assert ev is None

    # Step 2: Sudden drop at t=1.2 (cy drops from 150 to 250, h=100, ratio=1.5, angle=75°)
    box_fall = [100, 200, 250, 300]  # w=150, h=100, cy=250, ratio=1.5
    kin, ev = track.update(t=1.2, box=box_fall, torso_angle=75.0, person_conf=0.88)
    assert track.state == FallCandidateState.CANDIDATE, f"Expected CANDIDATE, got {track.state}"
    assert ev is None

    # Step 3: Person remains on the floor at t=1.5
    kin, ev = track.update(t=1.5, box=box_fall, torso_angle=78.0, person_conf=0.85)
    assert track.state == FallCandidateState.CANDIDATE
    assert ev is None

    # Step 4: At t=2.3 (sustained horizontal posture >= 1.0s), state transitions to FALL
    kin, ev = track.update(t=2.3, box=box_fall, torso_angle=80.0, person_conf=0.87)
    assert track.state == FallCandidateState.FALL, f"Expected FALL, got {track.state}"
    assert ev is not None, "Expected FallDetectionEvent to be triggered!"
    assert ev.track_id == 1
    assert ev.fall_score > 0.6, f"Expected fall score > 0.6, got {ev.fall_score}"
    assert "horizontal" in ev.posture_transition

    # Step 5: Person stands back up at t=4.0
    box_stand = [100, 50, 160, 250]
    kin, ev = track.update(t=4.0, box=box_stand, torso_angle=15.0, person_conf=0.95)
    assert track.state == FallCandidateState.NORMAL, f"Expected recovery to NORMAL, got {track.state}"


def test_false_positive_rejection():
    """Verify that someone who bends down and stands back up is NOT classified as a fall."""
    cfg = TemporalConfig(confirm_s=1.0)
    track = TrackState(track_id=2, config=cfg)

    # Person bends down quickly at t=0.5
    box_bend = [100, 100, 180, 220]  # w=80, h=120
    track.update(t=0.5, box=box_bend, torso_angle=45.0)

    # Person stands back up immediately at t=1.0
    box_stand = [100, 50, 160, 250]
    _, ev = track.update(t=1.0, box=box_stand, torso_angle=12.0)
    assert track.state == FallCandidateState.NORMAL
    assert ev is None, "Quick bending and recovery should not trigger a fall event!"


if __name__ == "__main__":
    test_fall_state_machine()
    test_false_positive_rejection()
    print("All state machine tests passed!")
