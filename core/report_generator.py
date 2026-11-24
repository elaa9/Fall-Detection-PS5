"""
Incident Report Generator.
Formats recorded incidents into professional Markdown and JSON exportable documents.
"""

from datetime import datetime
import json
from typing import List, Optional, Tuple
from core.telemetry import FallDetectionEvent, LLMIncidentAnalysis


def generate_incident_markdown_report(
    incidents: List[Tuple[FallDetectionEvent, Optional[LLMIncidentAnalysis]]],
    video_filename: str = "Live Stream",
) -> str:
    """Generates a structured medical/caregiver handover markdown report."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_events = len(incidents)
    confirmed_falls = sum(
        1
        for _, analysis in incidents
        if analysis and analysis.classification in ("confirmed_fall", "possible_fall")
    )

    md = []
    md.append("# 📋 Fall Detection & Tracking — Clinical Incident Report")
    md.append(f"**Generated:** {now_str}  ")
    md.append(f"**Video Source:** `{video_filename}`  ")
    md.append(f"**Total Incidents Logged:** {total_events}  ")
    md.append(f"**Confirmed/Potential Falls:** {confirmed_falls}  ")
    md.append("\n---\n")

    if not incidents:
        md.append("✅ **No fall incidents were detected during this monitoring session.**\n")
        return "\n".join(md)

    for idx, (event, analysis) in enumerate(incidents, 1):
        md.append(f"## Incident #{idx} — Event ID: `{event.event_id}`")
        md.append(f"- **Tracked Person ID:** `Person #{event.track_id}`")
        md.append(f"- **Video Timestamp:** `{event.timestamp_video:.2f}s`")
        md.append(f"- **CV Fall Confidence Score:** `{event.fall_score:.2f} / 1.00`")
        md.append(f"- **YOLO Detection Confidence:** `{event.person_detection_conf:.2f}`")
        md.append(f"- **Posture Transition:** `{event.posture_transition}`")
        md.append(f"- **Duration in Horizontal Position:** `{event.ground_position_duration:.1f}s`")
        if event.torso_angle is not None:
            md.append(f"- **Torso Inclination:** `{event.torso_angle:.1f}°`")
        md.append(f"- **Post-Impact Movement:** `{event.movement_after_event}`")

        md.append("\n### Supporting Visual Evidence:")
        for ev in event.supporting_evidence:
            md.append(f"- {ev}")

        md.append("\n### 🧠 Intelligent Reasoning (Qwen 3.5 / Ollama):")
        if analysis:
            risk_badge = {
                "critical": "🔴 CRITICAL",
                "high": "🟠 HIGH",
                "medium": "🟡 MEDIUM",
                "low": "🟢 LOW",
            }.get(analysis.risk_level.lower(), analysis.risk_level.upper())

            md.append(f"- **Classification:** `{analysis.classification}`")
            md.append(f"- **Risk Assessment:** {risk_badge}")
            md.append(f"- **Model Assessed Probability:** `{analysis.fall_probability_assessed:.2f}`")
            md.append(f"- **Engine / Model:** `{analysis.model_name}` ({analysis.status})")
            md.append(f"- **Clinical Reasoning:** {analysis.reasoning}")
            if analysis.alternative_explanations:
                md.append(f"- **Differential Explanations:** {', '.join(analysis.alternative_explanations)}")
            md.append(f"- **Recommended Action:** **{analysis.recommended_action}**")
            md.append(f"- **Human Verification Required:** `{'YES' if analysis.requires_human_verification else 'NO'}`")
        else:
            md.append("_Analysis in progress or pending..._")

        md.append("\n" + "=" * 40 + "\n")

    return "\n".join(md)


def generate_incident_json_export(
    incidents: List[Tuple[FallDetectionEvent, Optional[LLMIncidentAnalysis]]],
) -> str:
    """Exports full incidents telemetry and reasoning as a JSON string."""
    records = []
    for event, analysis in incidents:
        rec = {
            "telemetry": event.to_dict(),
            "llm_analysis": analysis.to_dict() if analysis else None,
        }
        records.append(rec)
    return json.dumps(records, indent=2)
