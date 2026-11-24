"""Tests for Ollama & Qwen 3.5 Integration."""
from core.telemetry import FallDetectionEvent
from reasoning.async_worker import AsyncIncidentAnalyst
from reasoning.ollama_service import OllamaService
from reasoning.prompts import format_fall_analysis_prompt


def test_prompt_formatting():
    event = FallDetectionEvent(
        event_id="TEST-001",
        track_id=3,
        timestamp_video=5.4,
        fall_score=0.92,
        person_detection_conf=0.96,
        current_posture="horizontal_lying",
        previous_posture="standing",
        posture_transition="standing_to_horizontal",
        vertical_displacement_ratio=0.65,
        ground_position_duration=2.5,
        torso_angle=78.5,
        aspect_ratio=1.65,
        supporting_evidence=["Significant vertical displacement", "Torso horizontal"],
    )
    prompt = format_fall_analysis_prompt(event)
    assert "TEST-001" in prompt
    assert "standing_to_horizontal" in prompt
    assert "78.5" in prompt


def test_ollama_fallback_analysis():
    """Verify that when Ollama is offline, the service provides structured, grounded fallback analysis."""
    service = OllamaService()
    event = FallDetectionEvent(
        event_id="TEST-002",
        track_id=4,
        timestamp_video=12.0,
        fall_score=0.88,
        person_detection_conf=0.90,
        current_posture="horizontal_lying",
        previous_posture="standing",
        posture_transition="standing_to_horizontal",
        vertical_displacement_ratio=0.55,
        ground_position_duration=3.0,
        torso_angle=82.0,
        aspect_ratio=1.70,
    )
    analysis = service.analyze_event(event)
    assert analysis is not None
    assert analysis.event_id == "TEST-002"
    assert analysis.classification in ("confirmed_fall", "possible_fall")
    assert analysis.risk_level in ("high", "critical")
    assert analysis.requires_human_verification is True
    assert len(analysis.reasoning) > 20
    assert len(analysis.recommended_action) > 10


def test_async_analyst_worker():
    """Verify that the background analyst processes events without blocking."""
    service = OllamaService()
    analyst = AsyncIncidentAnalyst(ollama_service=service)

    event = FallDetectionEvent(
        event_id="ASYNC-001",
        track_id=5,
        timestamp_video=8.2,
        fall_score=0.75,
        person_detection_conf=0.85,
        current_posture="horizontal_lying",
        previous_posture="standing",
        posture_transition="standing_to_horizontal",
        vertical_displacement_ratio=0.45,
        ground_position_duration=2.0,
        torso_angle=70.0,
        aspect_ratio=1.40,
    )

    submitted = analyst.submit_event(event)
    assert submitted is True

    # Duplicate submission of same event should be ignored
    resubmitted = analyst.submit_event(event)
    assert resubmitted is False

    import time
    time.sleep(0.5)

    incidents = analyst.get_all_incidents()
    assert len(incidents) >= 1
    ev, analysis = incidents[0]
    assert ev.event_id == "ASYNC-001"
    assert analysis is not None

    analyst.stop()


if __name__ == "__main__":
    test_prompt_formatting()
    test_ollama_fallback_analysis()
    test_async_analyst_worker()
    print("All Ollama reasoning tests passed!")
