"""Tests for Temporal Fall Detection State Machine."""
from core.config import TemporalConfig
from core.telemetry import FallCandidateState, FallDetectionEvent
from temporal.state_machine import TrackState
from temporal.track_manager import TrackManager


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


def test_single_fall_and_alert_per_person():
    """Verify that the same person only triggers one fall event and one alert across flickers, cooldowns, ID switches, and scene fallback."""
    cfg = TemporalConfig(
        aspect_thr=1.15,
        angle_thr=55.0,
        drop_thr=0.25,
        confirm_s=0.8,
        cooldown_s=2.0,
        lying_long_s=1.0,
        recovery_wait_s=0.8,
    )
    mgr = TrackManager(config=cfg)
    events = []

    box_stand = [100, 50, 160, 250]
    box_fall = [100, 200, 250, 300]

    # Standing
    for t in [0.0, 0.2, 0.4, 0.6]:
        _, ev = mgr.update_track(tid=1, t=t, box=box_stand, torso_angle=10.0)
        if ev:
            events.append(ev)

    # Fall and stay on floor past cooldown_s, with a brief 1-frame flicker at t=2.0
    for t in [0.8, 1.0, 1.2, 1.5, 1.8]:
        _, ev = mgr.update_track(tid=1, t=t, box=box_fall, torso_angle=75.0)
        if ev:
            events.append(ev)
        sc_ev = mgr.check_scene_fallback(t=t, any_lying_detected=True, enable_posture_only=True)
        if sc_ev:
            events.append(sc_ev)

    # Brief 1-frame non-lying flicker at t=2.0
    _, ev = mgr.update_track(tid=1, t=2.0, box=box_stand, torso_angle=15.0)
    if ev:
        events.append(ev)

    # Back to lying past cooldown_s, then ByteTrack ID switch to tid=2 at t=5.0
    for t in [2.2, 3.5, 4.5]:
        _, ev = mgr.update_track(tid=1, t=t, box=box_fall, torso_angle=78.0)
        if ev:
            events.append(ev)
        sc_ev = mgr.check_scene_fallback(t=t, any_lying_detected=True, enable_posture_only=True)
        if sc_ev:
            events.append(sc_ev)

    for t in [5.0, 6.0, 7.0]:
        _, ev = mgr.update_track(tid=2, t=t, box=box_fall, torso_angle=78.0)
        if ev:
            events.append(ev)
        sc_ev = mgr.check_scene_fallback(t=t, any_lying_detected=True, enable_posture_only=True)
        if sc_ev:
            events.append(sc_ev)

    events.extend(mgr.flush_pending_candidates(t=7.5))
    assert len(events) == 1, f"Expected exactly 1 fall event for the same person, got {len(events)}"


def test_no_fall_when_not_on_ground_or_no_person():
    """Verify no fall is triggered if person is not on the ground or no person is detected."""
    cfg = TemporalConfig(aspect_thr=1.10, confirm_s=0.5, lying_long_s=1.0)
    mgr = TrackManager(config=cfg)

    # 1. Wide box in upper half of frame (not on ground: y2=150 < 480 * 0.45 = 216)
    for t in [0.0, 0.3, 0.6, 1.0, 1.5]:
        kin, ev = mgr.update_track(
            tid=1, t=t, box=[100, 50, 260, 150], torso_angle=70.0, frame_height=480
        )
        assert ev is None, "Person in upper frame (not on ground) should not trigger a fall"
        assert not kin.is_horizontal

    # 2. Upright torso (10 deg) sitting close to webcam (wide box ratio=1.30, on lower half)
    for t in [2.0, 2.5, 3.0, 3.5]:
        kin, ev = mgr.update_track(
            tid=2, t=t, box=[100, 200, 360, 400], torso_angle=10.0, frame_height=480
        )
        assert ev is None, "Upright sitting person should not trigger a fall"

    # 3. Brief lying followed by no person detected -> scene fallback must NOT fire when any_lying_detected=False
    assert mgr.check_scene_fallback(t=4.0, any_lying_detected=True, enable_posture_only=True) is None
    assert mgr.check_scene_fallback(t=5.1, any_lying_detected=False, enable_posture_only=True) is None


if __name__ == "__main__":
    test_fall_state_machine()
    test_false_positive_rejection()
    test_single_fall_and_alert_per_person()
    test_no_fall_when_not_on_ground_or_no_person()
    print("All state machine tests passed!")
