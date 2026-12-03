"""
FallCare — Moniteur Caméra & Détection des Chutes (Port 8501)
"""

from datetime import datetime
import os
import tempfile
import time
import cv2
import streamlit as st

from backend.database import (
    EVIDENCE_DIR, get_all_residents, get_incident_counts,
    init_db, save_incident, update_incident_reasoning, write_live_state,
)
from backend.notifications import notification_service
from core.config import OllamaConfig, TemporalConfig, UIColors, VisionConfig
from core.live_capture import LiveCameraStream
from core.pipeline import VideoProcessingPipeline
from core.report_generator import generate_incident_json_export, generate_incident_markdown_report
from core.telemetry import FallCandidateState, FallDetectionEvent, LLMIncidentAnalysis
from reasoning.async_worker import AsyncIncidentAnalyst
from reasoning.ollama_service import OllamaService
from temporal.track_manager import TrackManager
from vision.detector import PersonDetector
from vision.pose import PoseEstimator

st.set_page_config(
    page_title="FallCare — Caméra",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

SOURCE_FILE = "Fichier Vidéo"
SOURCE_WEBCAM = "Webcam (temps réel)"
SOURCE_IP = "Caméra IP / RTSP"

st.session_state.setdefault("live_running", False)
st.session_state.setdefault("live_events", [])


def on_analysis_completed(analysis: LLMIncidentAnalysis):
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


# ---------- Sidebar ----------
with st.sidebar:
    st.title("📹 FallCare")
    st.link_button("🏥 Admin Dashboard", "http://localhost:8502", use_container_width=True)
    st.divider()

    st.subheader("Modèle & Détection")
    yolo_name = st.selectbox("YOLO", ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"], index=0)
    conf_thr = st.slider("Confiance YOLO", 0.05, 0.50, 0.15, 0.05)

    st.divider()
    pose_estimator = get_pose_estimator()
    use_pose = st.checkbox("MediaPipe Pose", value=pose_estimator.is_available,
                           disabled=not pose_estimator.is_available)
    stride = st.slider("Frame / N", 1, 5, 1)
    crop_mode = st.segmented_control(
        "Format",
        ["Auto", "Moitié droite (URFD)", "Plein écran"],
        default="Auto",
    )

    st.subheader("Seuils")
    posture_only = st.checkbox("Alerte au sol prolongée", value=True)
    lying_long_s = st.slider("Durée au sol (s)", 0.5, 5.0, 1.5, 0.25)
    aspect_thr = st.slider("Ratio L/H", 0.8, 2.0, 1.10, 0.05)
    angle_thr = st.slider("Angle tronc (°)", 30, 85, 50)
    drop_thr = st.slider("Vitesse chute", 0.1, 0.8, 0.20, 0.05)
    confirm_s = st.slider("Confirmation (s)", 0.3, 3.0, 0.80, 0.10)


# ---------- Main ----------
st.title("📹 Surveillance Caméra")

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("YOLO", yolo_name.replace(".pt", "").upper())
with m2:
    st.metric("Pose", "33 pts" if use_pose else "Off")
with m3:
    counts = get_incident_counts()
    st.metric("Alertes", counts["pending"], f"{counts['total']} total")

st.divider()

residents = get_all_residents()
col_src1, col_src2, col_src3 = st.columns(3)
with col_src1:
    source_mode = st.radio(
        "Source",
        [SOURCE_FILE, SOURCE_WEBCAM, SOURCE_IP],
        horizontal=True,
        disabled=st.session_state.live_running,
    )
with col_src2:
    camera_id = st.selectbox("Caméra", ["CAM-01 (Salon)", "CAM-02 (Chambre)", "CAM-03 (Couloir)"])
with col_src3:
    room_options = [f"{r['room']} — {r['name']}" for r in residents] if residents else ["Chambre 102 — Mme. Jeanne Dupont"]
    selected_room_full = st.selectbox("Chambre / Résident", room_options)
    selected_room = selected_room_full.split(" — ")[0]
    resident_name = selected_room_full.split(" — ")[1] if " — " in selected_room_full else ""

is_live = source_mode != SOURCE_FILE


def build_pipeline():
    detector = get_detector(yolo_name, conf_thr)
    detector.set_model(yolo_name)
    detector.conf_threshold = conf_thr
    temp_cfg = TemporalConfig(
        aspect_thr=aspect_thr, angle_thr=angle_thr, drop_thr=drop_thr,
        confirm_s=confirm_s, lying_long_s=lying_long_s,
    )
    track_manager = TrackManager(config=temp_cfg)
    analyst = get_async_analyst()
    analyst.service.cfg.enabled = False
    pipeline = VideoProcessingPipeline(
        detector=detector, pose_estimator=pose_estimator,
        track_manager=track_manager, analyst=analyst,
    )
    return pipeline, track_manager, analyst


def record_incident(ev: FallDetectionEvent, frame_bgr, reasoning: str, action: str, risk_level: str = None):
    """Saves snapshot + DB incident and sends the caregiver notification."""
    risk = risk_level or ("HIGH" if ev.fall_score >= 0.75 else "MEDIUM")
    snapshot_path = os.path.join(EVIDENCE_DIR, f"{ev.event_id}.jpg")
    if frame_bgr is not None:
        cv2.imwrite(snapshot_path, frame_bgr)
    save_incident(
        event_id=ev.event_id, timestamp_video=ev.timestamp_video,
        track_id=ev.track_id, fall_score=ev.fall_score,
        person_detection_conf=ev.person_detection_conf,
        posture_transition=ev.posture_transition,
        ground_position_duration=ev.ground_position_duration,
        torso_angle=ev.torso_angle, aspect_ratio=ev.aspect_ratio,
        risk_level=risk,
        qwen_classification="possible_fall",
        qwen_reasoning="Analyse en cours...",
        recommended_action="Vérification physique requise.",
        camera_id=camera_id, room=selected_room, snapshot_path=snapshot_path,
    )
    notification_service.notify_fall_incident(
        event_id=ev.event_id, room=selected_room,
        resident_name=resident_name, fall_score=ev.fall_score,
        risk_level=risk, qwen_reasoning=reasoning,
        recommended_action=action, snapshot_path=snapshot_path,
    )


def render_exports(incidents):
    st.divider()
    st.subheader("📑 Exporter")
    exp_c1, exp_c2 = st.columns(2)
    with exp_c1:
        st.download_button("📥 Rapport Markdown", data=generate_incident_markdown_report(incidents),
                           file_name=f"rapport_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                           mime="text/markdown", use_container_width=True)
    with exp_c2:
        st.download_button("📥 Données JSON", data=generate_incident_json_export(incidents),
                           file_name=f"telemetrie_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                           mime="application/json", use_container_width=True)


cam_short_id = camera_id.split(" ")[0]

# =====================================================================
# LIVE CAMERA MODE (webcam / IP camera) — real-time detection
# =====================================================================
if is_live:
    if source_mode == SOURCE_WEBCAM:
        lc1, lc2 = st.columns(2)
        with lc1:
            cam_index = st.number_input("Index webcam", min_value=0, max_value=10, value=0, step=1,
                                        help="0 = webcam intégrée, 1+ = caméras USB supplémentaires",
                                        disabled=st.session_state.live_running)
        with lc2:
            resolution = st.selectbox("Résolution", ["640x480", "1280x720", "Native"],
                                      disabled=st.session_state.live_running)
        live_source = int(cam_index)
    else:
        live_url = st.text_input(
            "URL du flux (RTSP / HTTP)",
            placeholder="rtsp://user:pass@192.168.1.20:554/stream1  ou  http://192.168.1.20:8080/video",
            disabled=st.session_state.live_running,
        )
        resolution = "Native"
        live_source = live_url.strip() or None

    b1, b2, _ = st.columns([2, 2, 6])
    with b1:
        st.button("🔴 Démarrer le direct", type="primary", use_container_width=True,
                  disabled=st.session_state.live_running or live_source is None,
                  on_click=lambda: st.session_state.update(live_running=True, live_events=[]))
    with b2:
        st.button("⏹️ Arrêter", use_container_width=True,
                  disabled=not st.session_state.live_running,
                  on_click=lambda: st.session_state.update(live_running=False))

    if st.session_state.live_running and live_source is not None:
        req_w, req_h = (None, None)
        if resolution != "Native":
            req_w, req_h = (int(v) for v in resolution.split("x"))

        stream = LiveCameraStream(live_source, width=req_w, height=req_h,
                                  reconnect=isinstance(live_source, str))
        with st.spinner("Connexion à la caméra..."):
            started = stream.start()
        if not started:
            st.session_state.live_running = False
            st.error(f"❌ {stream.last_error or 'Caméra indisponible.'} "
                     "Vérifiez qu'elle est branchée et qu'aucune autre application ne l'utilise.")
            st.stop()

        pipeline, track_manager, analyst = build_pipeline()

        c1, c2 = st.columns([7, 5])
        with c1:
            frame_slot = st.empty()
            fps_slot = st.empty()
        with c2:
            stat_slot = st.empty()
            st.subheader("📜 Alertes")
            log_slot = st.empty()

        saved_ids = set()
        seq = -1
        frame_idx = 0
        t0 = time.monotonic()
        fps_ema = 0.0
        last_tick = t0
        try:
            while True:
                frame, seq = stream.read(last_seq=seq, timeout_s=3.0)
                if frame is None:
                    if not stream.is_running:
                        stat_slot.error("❌ Flux caméra perdu.")
                        break
                    stat_slot.warning("⏳ En attente d'images de la caméra...")
                    continue
                frame_idx += 1
                if frame_idx % stride:
                    continue

                if crop_mode == "Moitié droite (URFD)":
                    frame = frame[:, frame.shape[1] // 2:].copy()

                now = time.monotonic()
                t = now - t0  # real wall-clock time drives the temporal state machine
                annotated_frame, any_fall, new_events, stats = pipeline.process_frame(
                    frame=frame, t=t, conf_thr=conf_thr,
                    use_pose=use_pose, enable_posture_only=posture_only,
                )

                for ev in new_events:
                    if ev.event_id in saved_ids:
                        continue
                    saved_ids.add(ev.event_id)
                    record_incident(
                        ev, annotated_frame,
                        reasoning="Chute détectée en direct : descente rapide et posture horizontale.",
                        action="Inspecter immédiatement l'état du résident.",
                    )
                    tid_label = f"ID {ev.track_id}" if ev.track_id != -1 else "Non suivi"
                    st.session_state.live_events.append(
                        f"🚨 **{datetime.now().strftime('%H:%M:%S')}** — Chute ({tid_label}) | Score: `{ev.fall_score:.2f}`"
                    )

                dt = now - last_tick
                last_tick = now
                if dt > 0:
                    fps_ema = (1.0 / dt) if fps_ema == 0 else 0.9 * fps_ema + 0.1 * (1.0 / dt)

                if any_fall:
                    stat_slot.error("🚨 **CHUTE DÉTECTÉE**")
                else:
                    stat_slot.success(f"✅ Normal — {stats['person_count']} personne(s)")

                frame_slot.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB",
                                 use_container_width=True)
                fps_slot.caption(f"🔴 EN DIRECT · {fps_ema:.1f} FPS traités · {int(t // 60):02d}:{int(t % 60):02d}")
                log_slot.markdown("\n\n".join(reversed(st.session_state.live_events[-8:])) or "_Aucune alerte._")

                if frame_idx % 5 == 0 or any_fall:
                    write_live_state(
                        camera_id=cam_short_id, room=selected_room, resident_name=resident_name,
                        person_count=stats.get("person_count", 0), any_fall=bool(any_fall),
                        status="STREAMING", frame_bgr=annotated_frame,
                    )
        finally:
            # Runs on Stop click / widget change too (Streamlit interrupts the script with an exception)
            stream.stop()
            write_live_state(
                camera_id=cam_short_id, room=selected_room, resident_name=resident_name,
                person_count=0, any_fall=False, status="STOPPED",
            )
        st.session_state.live_running = False

    elif st.session_state.get("live_events"):
        st.info(f"Direct arrêté — {len(st.session_state.live_events)} chute(s) enregistrée(s) pendant la session.")
        st.markdown("\n\n".join(reversed(st.session_state.live_events[-8:])))
        render_exports(get_async_analyst().get_all_incidents())

# =====================================================================
# VIDEO FILE MODE
# =====================================================================
else:
    uploaded_file = st.file_uploader("Vidéo", type=["mp4", "avi", "mov", "mkv"])
    video_source = None
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            video_source = tmp.name

    start_monitoring = st.button("🚀 Démarrer la Surveillance", type="primary")

    if video_source is not None and start_monitoring:
        pipeline, track_manager, analyst = build_pipeline()

        cap = cv2.VideoCapture(video_source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w_orig = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1
        h_orig = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1

        is_urfd = False
        if crop_mode == "Moitié droite (URFD)":
            is_urfd = True
        elif crop_mode == "Auto":
            name = uploaded_file.name.lower()
            if "cam0" in name or "urfall" in name or (w_orig / h_orig >= 1.8):
                is_urfd = True

        c1, c2 = st.columns([7, 5])
        with c1:
            frame_slot = st.empty()
            progress_bar = st.progress(0.0)
        with c2:
            stat_slot = st.empty()
            st.subheader("📜 Alertes")
            log_slot = st.empty()

        frame_idx = 0
        t = 0.0
        event_strings = []
        last_saved_events = set()
        latest_annotated_frame = None

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % stride:
                    continue
                t = frame_idx / fps

                if is_urfd:
                    frame = frame[:, frame.shape[1] // 2:].copy()

                annotated_frame, any_fall, new_events, stats = pipeline.process_frame(
                    frame=frame, t=t, conf_thr=conf_thr,
                    use_pose=use_pose, enable_posture_only=posture_only,
                )
                latest_annotated_frame = annotated_frame

                for ev in new_events:
                    if ev.event_id not in last_saved_events:
                        last_saved_events.add(ev.event_id)
                        record_incident(
                            ev, annotated_frame,
                            reasoning="Déplacement vertical rapide et posture horizontale prolongée.",
                            action="Inspecter immédiatement l'état du résident.",
                        )
                        tid_label = f"ID {ev.track_id}" if ev.track_id != -1 else "Non suivi"
                        event_strings.append(
                            f"🚨 **t={ev.timestamp_video:.1f}s** — Chute ({tid_label}) | Score: `{ev.fall_score:.2f}`"
                        )

                if any_fall:
                    stat_slot.error("🚨 **CHUTE DÉTECTÉE**")
                else:
                    stat_slot.success(f"✅ Normal — {stats['person_count']} personne(s)")

                frame_slot.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                if total_frames > 0:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))
                log_slot.markdown("\n\n".join(reversed(event_strings[-5:])) or "_Aucune alerte._")

                if frame_idx % 5 == 0 or any_fall:
                    write_live_state(
                        camera_id=cam_short_id, room=selected_room, resident_name=resident_name,
                        person_count=stats.get("person_count", 0), any_fall=bool(any_fall),
                        status="STREAMING", frame_bgr=annotated_frame,
                    )
        finally:
            cap.release()
            write_live_state(
                camera_id=cam_short_id, room=selected_room, resident_name=resident_name,
                person_count=0, any_fall=False, status="STOPPED",
            )
            try:
                os.remove(video_source)
            except Exception:
                pass

        if hasattr(track_manager, "flush_pending_candidates"):
            for ev in track_manager.flush_pending_candidates(t=t):
                if ev.event_id not in last_saved_events:
                    last_saved_events.add(ev.event_id)
                    analyst.submit_event(ev)
                    event_strings.append(f"🚨 **t={ev.timestamp_video:.1f}s** — Chute fin de séquence (ID {ev.track_id})")
                    stat_slot.error("🚨 **CHUTE DÉTECTÉE**")
                    record_incident(
                        ev, latest_annotated_frame,
                        reasoning="Chute confirmée en fin de séquence.",
                        action="Intervention soignante requise.",
                        risk_level="HIGH",
                    )

        if event_strings:
            stat_slot.error(f"🚨 {len(event_strings)} chute(s)")
            st.success(f"✅ Terminé — {len(event_strings)} chute(s) enregistrée(s).")
        else:
            st.info("Terminé — Aucune chute.")

        render_exports(analyst.get_all_incidents())
