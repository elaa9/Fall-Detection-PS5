"""
Fall Detection & Tracking — Système intelligent de détection et de suivi des chutes
Application 1 : Moniteur Caméra Temps Réel & Détection des Chutes (Port 8501)

Lancer : streamlit run app.py --server.port 8501
Tableau de bord admin : streamlit run admin_dashboard.py --server.port 8502
"""

from datetime import datetime
import os
import tempfile
import time
import cv2
import numpy as np
import streamlit as st

from backend.database import (
    EVIDENCE_DIR,
    get_all_residents,
    get_incident_counts,
    init_db,
    save_incident,
    update_incident_reasoning,
)
from backend.notifications import notification_service
from core.config import OllamaConfig, TemporalConfig, UIColors, VisionConfig
from core.pipeline import VideoProcessingPipeline
from core.report_generator import (
    generate_incident_json_export,
    generate_incident_markdown_report,
)
from core.telemetry import FallCandidateState, FallDetectionEvent, LLMIncidentAnalysis
from reasoning.async_worker import AsyncIncidentAnalyst
from reasoning.ollama_service import OllamaService
from temporal.track_manager import TrackManager
from vision.detector import PersonDetector
from vision.pose import PoseEstimator

# --------------------------------------------------------------------------
# Streamlit Configuration & Caching
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="FallCare — Surveillance Caméra",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()


def on_analysis_completed(analysis: LLMIncidentAnalysis):
    """Callback fired by background worker when Qwen finishes reasoning."""
    try:
        update_incident_reasoning(
            event_id=analysis.event_id,
            classification=analysis.classification,
            risk_level=analysis.risk_level,
            reasoning=analysis.reasoning,
            recommended_action=analysis.recommended_action,
        )
    except Exception:
        pass


@st.cache_resource
def get_detector(model_name: str, conf: float) -> PersonDetector:
    return PersonDetector(model_name=model_name, conf_threshold=conf)


@st.cache_resource
def get_pose_estimator() -> PoseEstimator:
    return PoseEstimator()


@st.cache_resource
def get_ollama_service() -> OllamaService:
    return OllamaService()


@st.cache_resource
def get_async_analyst() -> AsyncIncidentAnalyst:
    service = get_ollama_service()
    return AsyncIncidentAnalyst(ollama_service=service, on_complete_callback=on_analysis_completed)


# --------------------------------------------------------------------------
# Sidebar Navigation & Detection Controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/cctv.png", width=64)
    st.title("FallCare Caméra")
    st.caption("Surveillance Vidéo & Détection Intelligente des Chutes")

    st.info("🏥 **Supervision EHPAD :**\nAccédez au portail soignant sur le port **8502**.")
    st.link_button("🏥 Ouvrir l'Admin Dashboard (Port 8502)", "http://localhost:8502", use_container_width=True)
    st.divider()

    # Shared Vision & Detection Settings
    st.subheader("⚙️ Paramètres Vision & IA")
    yolo_name = st.selectbox(
        "Modèle YOLO",
        ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"],
        index=0,
        help="YOLO11 Nano/Small ou YOLOv8 Nano pour la détection humaine.",
    )
    conf_thr = st.slider("Seuil confiance YOLO", 0.05, 0.50, 0.15, 0.05)

    pose_estimator = get_pose_estimator()
    use_pose = st.checkbox(
        "MediaPipe Pose (33 points clés)",
        value=pose_estimator.is_available,
        disabled=not pose_estimator.is_available,
    )
    stride = st.slider("Traiter 1 image sur N", 1, 5, 1)

    crop_mode = st.segmented_control(
        "Format vidéo",
        ["Auto (détecte URFD)", "Moitié droite (URFD)", "Plein écran"],
        default="Auto (détecte URFD)",
    )

    st.subheader("⏱️ Cinématique & Seuils")
    posture_only = st.checkbox("Alerte au sol prolongée", value=True)
    lying_long_s = st.slider("Durée au sol (s)", 0.5, 5.0, 1.5, 0.25)
    aspect_thr = st.slider("Ratio largeur/hauteur", 0.8, 2.0, 1.10, 0.05)
    angle_thr = st.slider("Angle tronc (°)", 30, 85, 50)
    drop_thr = st.slider("Vitesse chute", 0.1, 0.8, 0.20, 0.05)
    confirm_s = st.slider("Confirmation (s)", 0.3, 3.0, 0.80, 0.10)

    st.divider()
    st.subheader("🧠 Audit LLM Qwen 3.5")
    ollama_service = get_ollama_service()
    is_connected, available_models, selected_qwen = ollama_service.check_connection()
    enable_ollama = st.checkbox("Activer audit Qwen 3.5", value=True)

    if is_connected:
        st.success("🟢 Ollama connecté")
        model_choice = st.selectbox(
            "Modèle actif",
            available_models if available_models else ["qwen2.5:latest"],
            index=0 if not selected_qwen or selected_qwen not in available_models else available_models.index(selected_qwen),
        )
    else:
        st.warning("🟠 Mode Repli Local (Cinématique active)")
        if st.button("🔄 Reconnecter Ollama"):
            st.rerun()


# ==========================================================================
# PAGE PRINCIPALE : SURVEILLANCE CAMÉRA EN TEMPS RÉEL
# ==========================================================================
st.title("📹 Surveillance Caméra & Détection en Direct")
st.caption("Flux vidéo en direct, détection YOLO, suivi ByteTrack, pose MediaPipe et transmission automatique vers l'EHPAD.")

# Top Status Metrics
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric("Détecteur YOLO", yolo_name.replace(".pt", "").upper(), "Actif")
with m2:
    st.metric("Suivi ByteTrack", "Multi-Personne", "ID Persistant")
with m3:
    st.metric("MediaPipe Pose", "33 Keypoints" if use_pose else "Désactivé", "OK" if use_pose else "Off")
with m4:
    st.metric("Audit LLM", "Qwen 3.5" if is_connected else "Mode Repli", "En ligne" if is_connected else "Local")
with m5:
    counts = get_incident_counts()
    st.metric("Alertes en Attente", counts["pending"], f"{counts['total']} total")

st.divider()

# Camera Stream Source Selection
residents = get_all_residents()
col_src1, col_src2, col_src3 = st.columns([2, 2, 2])
with col_src1:
    source_mode = st.radio("Source de Surveillance", ["Fichier Vidéo (UP-Fall, Le2i)", "Webcam en Direct (Caméra 0)"], horizontal=True)
with col_src2:
    camera_id = st.selectbox("ID Caméra", ["CAM-01 (Salon)", "CAM-02 (Chambre)", "CAM-03 (Couloir)"])
with col_src3:
    room_options = [f"{r['room']} — {r['name']}" for r in residents] if residents else ["Chambre 102 — Mme. Jeanne Dupont"]
    selected_room_full = st.selectbox("Chambre / Résident associé", room_options)
    selected_room = selected_room_full.split(" — ")[0]
    resident_name = selected_room_full.split(" — ")[1] if " — " in selected_room_full else ""

video_source = None
uploaded_file = None

if source_mode == "Fichier Vidéo (UP-Fall, Le2i)":
    uploaded_file = st.file_uploader("Charger une séquence vidéo", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_source = tmp_file.name
else:
    video_source = 0  # Default local webcam

start_monitoring = st.button("🚀 Démarrer la Surveillance en Temps Réel", type="primary")

if video_source is not None and start_monitoring:
    detector = get_detector(yolo_name, conf_thr)
    detector.set_model(yolo_name)
    detector.conf_threshold = conf_thr

    temp_cfg = TemporalConfig(
        aspect_thr=aspect_thr,
        angle_thr=angle_thr,
        drop_thr=drop_thr,
        confirm_s=confirm_s,
        lying_long_s=lying_long_s,
    )
    track_manager = TrackManager(config=temp_cfg)
    analyst = get_async_analyst()
    analyst.service.cfg.enabled = enable_ollama

    pipeline = VideoProcessingPipeline(
        detector=detector,
        pose_estimator=pose_estimator,
        track_manager=track_manager,
        analyst=analyst,
    )

    cap = cv2.VideoCapture(video_source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if isinstance(video_source, str) else 300
    w_orig = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1
    h_orig = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1

    is_urfd = False
    if crop_mode == "Moitié droite (URFD)":
        is_urfd = True
    elif crop_mode == "Auto (détecte URFD)" and uploaded_file:
        if "cam0" in uploaded_file.name.lower() or "urfall" in uploaded_file.name.lower() or (w_orig / h_orig >= 1.8):
            is_urfd = True

    c1, c2 = st.columns([7, 5])
    with c1:
        frame_slot = st.empty()
        progress_bar = st.progress(0.0)
    with c2:
        stat_slot = st.empty()
        st.subheader("📜 Journal des Alertes Récentes")
        log_slot = st.empty()
        st.subheader("🧠 Analyse Cognitive Qwen 3.5")
        llm_slot = st.empty()

    frame_idx = 0
    event_strings = []
    start_time = time.time()
    last_saved_events = set()
    latest_annotated_frame = None

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % stride:
            continue
        t = frame_idx / fps

        if is_urfd:
            frame = frame[:, frame.shape[1] // 2 :].copy()

        annotated_frame, any_fall, new_events, stats = pipeline.process_frame(
            frame=frame,
            t=t,
            conf_thr=conf_thr,
            use_pose=use_pose,
            enable_posture_only=posture_only,
        )
        latest_annotated_frame = annotated_frame

        # Process new fall events: Save snapshot & persist to SQLite DB & notify
        for ev in new_events:
            if ev.event_id not in last_saved_events:
                last_saved_events.add(ev.event_id)

                # 1. Save evidence snapshot image
                snapshot_filename = f"{ev.event_id}.jpg"
                snapshot_path = os.path.join(EVIDENCE_DIR, snapshot_filename)
                cv2.imwrite(snapshot_path, annotated_frame)

                # 2. Persist to SQLite database
                save_incident(
                    event_id=ev.event_id,
                    timestamp_video=ev.timestamp_video,
                    track_id=ev.track_id,
                    fall_score=ev.fall_score,
                    person_detection_conf=ev.person_detection_conf,
                    posture_transition=ev.posture_transition,
                    ground_position_duration=ev.ground_position_duration,
                    torso_angle=ev.torso_angle,
                    aspect_ratio=ev.aspect_ratio,
                    risk_level="HIGH" if ev.fall_score >= 0.75 else "MEDIUM",
                    qwen_classification="possible_fall",
                    qwen_reasoning="Événement en cours d'analyse cognitive...",
                    recommended_action="Vérification physique requise immédiatement.",
                    camera_id=camera_id,
                    room=selected_room,
                    snapshot_path=snapshot_path,
                )

                # 3. Trigger In-App Notification & Email
                notification_service.notify_fall_incident(
                    event_id=ev.event_id,
                    room=selected_room,
                    resident_name=resident_name,
                    fall_score=ev.fall_score,
                    risk_level="HIGH" if ev.fall_score >= 0.75 else "MEDIUM",
                    qwen_reasoning="Déplacement vertical rapide et posture horizontale prolongée au sol.",
                    recommended_action="Inspecter immédiatement l'état du résident.",
                    snapshot_path=snapshot_path,
                )

                tid_label = f"ID {ev.track_id}" if ev.track_id != -1 else "Personne non suivie"
                event_strings.append(
                    f"🚨 **t={ev.timestamp_video:.1f}s** — Chute ({tid_label}) [{selected_room}] "
                    f"| Conf: `{ev.fall_score:.2f}` | Enregistré en BDD & Notifié"
                )

        if any_fall:
            stat_slot.error("🚨 **CHUTE DÉTECTÉE — ALERTE ACTIVE**")
        else:
            stat_slot.success(f"✅ Surveillance Normale ({stats['person_count']} personne(s) suivie(s))")

        frame_slot.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        if total_frames > 0:
            progress_bar.progress(min(frame_idx / total_frames, 1.0))
        log_slot.markdown("\n\n".join(reversed(event_strings[-5:])) or "_Aucune alerte pour le moment._")

        # Update live LLM reasoning card
        incidents = analyst.get_all_incidents()
        if incidents:
            llm_cards = []
            for ev, analysis in incidents[:2]:
                if analysis:
                    risk_color = {"critical": "red", "high": "orange", "medium": "blue", "low": "green"}.get(analysis.risk_level.lower(), "gray")
                    llm_cards.append(
                        f"**Alerte `{ev.event_id}` (ID {ev.track_id})** — :{risk_color}[**{analysis.risk_level.upper()}**]  \n"
                        f"📝 {analysis.reasoning}  \n"
                        f"🛡️ **Action :** **{analysis.recommended_action}**"
                    )
                else:
                    llm_cards.append(f"⏳ _Analyse cognitive de `{ev.event_id}` en cours..._")
            llm_slot.markdown("\n\n---\n\n".join(llm_cards))

    cap.release()
    if isinstance(video_source, str) and os.path.exists(video_source) and uploaded_file:
        try:
            os.remove(video_source)
        except Exception:
            pass

    # Flush any candidate still on the ground at sequence end
    if hasattr(track_manager, "flush_pending_candidates"):
        flushed = track_manager.flush_pending_candidates(t=t if "t" in locals() else 0.0)
        for ev in flushed:
            if ev.event_id not in last_saved_events:
                last_saved_events.add(ev.event_id)
                analyst.submit_event(ev)
                event_strings.append(f"🚨 **t={ev.timestamp_video:.1f}s** — Chute confirmée en fin de séquence (ID {ev.track_id})")
                stat_slot.error("🚨 **CHUTE DÉTECTÉE — ALERTE ACTIVE**")

                # Snapshot
                snapshot_filename = f"{ev.event_id}.jpg"
                snapshot_path = os.path.join(EVIDENCE_DIR, snapshot_filename)
                if latest_annotated_frame is not None:
                    cv2.imwrite(snapshot_path, latest_annotated_frame)

                # Save to database
                save_incident(
                    event_id=ev.event_id,
                    timestamp_video=ev.timestamp_video,
                    track_id=ev.track_id,
                    fall_score=ev.fall_score,
                    person_detection_conf=ev.person_detection_conf,
                    posture_transition=ev.posture_transition,
                    ground_position_duration=ev.ground_position_duration,
                    torso_angle=ev.torso_angle,
                    aspect_ratio=ev.aspect_ratio,
                    camera_id=camera_id,
                    room=selected_room,
                    snapshot_path=snapshot_path,
                )

                # Trigger notification
                notification_service.notify_fall_incident(
                    event_id=ev.event_id,
                    room=selected_room,
                    resident_name=resident_name,
                    fall_score=ev.fall_score,
                    risk_level="HIGH",
                    qwen_reasoning="Chute confirmée au sol en fin de séquence.",
                    recommended_action="Intervention soignante requise.",
                    snapshot_path=snapshot_path,
                )

    # Refresh final cards
    time.sleep(0.5)
    final_incidents = analyst.get_all_incidents()
    if final_incidents:
        llm_cards = []
        for ev, analysis in final_incidents[:3]:
            if analysis:
                risk_color = {"critical": "red", "high": "orange", "medium": "blue", "low": "green"}.get(analysis.risk_level.lower(), "gray")
                llm_cards.append(
                    f"**Alerte `{ev.event_id}`** — :{risk_color}[**{analysis.risk_level.upper()}**]  \n"
                    f"📝 {analysis.reasoning}  \n"
                    f"🛡️ **Action :** **{analysis.recommended_action}**"
                )
        if llm_cards:
            llm_slot.markdown("\n\n---\n\n".join(llm_cards))

    if event_strings:
        stat_slot.error(f"🚨 **CHUTE DÉTECTÉE — {len(event_strings)} INCIDENT(S) ENREGISTRÉ(S)**")
        st.success(f"🎉 Surveillance terminée. {len(event_strings)} chute(s) enregistrée(s) dans la base de données de l'EHPAD.")
    else:
        st.info("Surveillance terminée : Aucune chute détectée sur cette séquence.")

    # Export report buttons
    st.divider()
    st.subheader("📑 Exporter le Bilan de Surveillance")
    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        md_report = generate_incident_markdown_report(final_incidents)
        st.download_button(
            "📥 Télécharger le Rapport Médical (Markdown)",
            data=md_report,
            file_name=f"rapport_chute_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with exp_c2:
        json_report = generate_incident_json_export(final_incidents)
        st.download_button(
            "📥 Exporter les Données Brutes (JSON)",
            data=json_report,
            file_name=f"telemetrie_chute_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )
