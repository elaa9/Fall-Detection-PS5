"""Démo Fall Detection & Tracking
YOLO (détection) + ByteTrack (suivi) + MediaPipe Pose (posture) + règles de chute.

Lancer :  streamlit run app.py
"""
import math
import tempfile
from collections import deque

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

try:
    import mediapipe as mp

    MP_POSE = mp.solutions.pose
except Exception:  # mediapipe absent ou API différente -> on continue sans pose
    mp = None
    MP_POSE = None


# --------------------------------------------------------------------------
# Logique de décision
# --------------------------------------------------------------------------
class TrackState:
    """État de détection de chute pour une personne suivie (un ID ByteTrack)."""

    NORMAL, CANDIDATE, FALL = "NORMAL", "CANDIDAT", "CHUTE"

    def __init__(self, params):
        self.p = params
        self.hist = deque()  # (t, cy, h)
        self.state = self.NORMAL
        self.lying_since = None
        self.candidate_since = None
        self.alerted = False

    def update(self, t, box, angle):
        x1, y1, x2, y2 = box
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        cy = (y1 + y2) / 2
        ratio = w / h

        self.hist.append((t, cy, h))
        while self.hist and t - self.hist[0][0] > 1.0:
            self.hist.popleft()

        # Chute rapide : descente du centroïde (en fraction de la hauteur) sur ~1 s
        min_cy = min(c for _, c, _ in self.hist)
        max_h = max(hh for _, _, hh in self.hist)
        drop = (cy - min_cy) / max_h

        lying = ratio > self.p["aspect_thr"] or (
            angle is not None and angle > self.p["angle_thr"]
        )

        if lying:
            self.lying_since = self.lying_since or t
        else:
            self.lying_since = None

        if self.state == self.NORMAL:
            if drop > self.p["drop_thr"] and lying:
                self.state, self.candidate_since = self.CANDIDATE, t
        elif self.state == self.CANDIDATE:
            if not lying and t - self.candidate_since > 0.5:
                self.state = self.NORMAL  # la personne s'est relevée
            elif self.lying_since and t - self.lying_since >= self.p["confirm_s"]:
                self.state = self.FALL
        elif self.state == self.FALL:
            if not lying:
                self.state, self.alerted = self.NORMAL, False

        return {"ratio": ratio, "angle": angle, "drop": drop, "lying": lying}


def torso_angle(landmarks, w, h):
    """Angle (°) du tronc par rapport à la verticale : 0 = debout, 90 = couché."""
    L = MP_POSE.PoseLandmark
    pts = [landmarks[i] for i in (L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP)]
    if any(p.visibility < 0.3 for p in pts):
        return None
    sh = np.array([(pts[0].x + pts[1].x) / 2 * w, (pts[0].y + pts[1].y) / 2 * h])
    hip = np.array([(pts[2].x + pts[3].x) / 2 * w, (pts[2].y + pts[3].y) / 2 * h])
    dx, dy = abs(sh[0] - hip[0]), abs(sh[1] - hip[1])
    return math.degrees(math.atan2(dx, dy + 1e-6))


# --------------------------------------------------------------------------
# Traitement vidéo
# --------------------------------------------------------------------------
@st.cache_resource
def load_yolo(name):
    return YOLO(name)


def process(video_path, params, yolo_name, use_pose, stride, frame_slot, stat_slot, log_slot):
    model = load_yolo(yolo_name)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    pose = (
        MP_POSE.Pose(static_image_mode=True, model_complexity=1)
        if (use_pose and MP_POSE)
        else None
    )
    states, events, idx = {}, [], 0
    bar = st.progress(0.0)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        t = idx / fps

        res = model.track(
            frame, persist=True, classes=[0], tracker="bytetrack.yaml", verbose=False
        )[0]
        any_fall = False

        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.cpu().numpy().astype(int)
            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = [int(v) for v in box]
                angle = None
                if pose is not None:
                    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                    if crop.size:
                        r = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        if r.pose_landmarks:
                            ch, cw = crop.shape[:2]
                            angle = torso_angle(r.pose_landmarks.landmark, cw, ch)
                            mp.solutions.drawing_utils.draw_landmarks(
                                crop, r.pose_landmarks, MP_POSE.POSE_CONNECTIONS
                            )

                st_ = states.setdefault(tid, TrackState(params))
                info = st_.update(t, (x1, y1, x2, y2), angle)

                color = {"NORMAL": (0, 200, 0), "CANDIDAT": (0, 165, 255), "CHUTE": (0, 0, 255)}[st_.state]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID{tid} {st_.state} r={info['ratio']:.2f}"
                if angle is not None:
                    label += f" a={angle:.0f}"
                cv2.putText(frame, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if st_.state == TrackState.FALL:
                    any_fall = True
                    if not st_.alerted:
                        st_.alerted = True
                        events.append(f"🚨 t={t:5.1f}s — chute détectée (ID {tid})")

        if any_fall:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 8)
            stat_slot.error("🚨 CHUTE DÉTECTÉE")
        else:
            stat_slot.success("✅ Aucune chute")

        frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        log_slot.markdown("\n\n".join(events) or "_Aucun événement_")
        bar.progress(min(idx / total, 1.0))

    cap.release()
    if pose:
        pose.close()
    return events


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
st.set_page_config(page_title="Fall Detection & Tracking", layout="wide")
st.title("Fall Detection & Tracking — démo")
st.caption("YOLO → ByteTrack → MediaPipe Pose → règles → alerte")

with st.sidebar:
    st.header("Paramètres")
    yolo_name = st.selectbox("Modèle YOLO", ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"])
    use_pose = st.checkbox("Utiliser MediaPipe Pose", value=MP_POSE is not None, disabled=MP_POSE is None)
    stride = st.slider("Traiter 1 image sur N", 1, 5, 2)
    params = {
        "aspect_thr": st.slider("Ratio largeur/hauteur (couché)", 0.8, 2.0, 1.2, 0.05),
        "angle_thr": st.slider("Angle du tronc (°)", 30, 85, 60),
        "drop_thr": st.slider("Chute rapide (× hauteur / s)", 0.1, 0.8, 0.3, 0.05),
        "confirm_s": st.slider("Confirmation (s couché)", 0.5, 4.0, 1.5, 0.25),
    }

up = st.file_uploader("Vidéo à analyser", type=["mp4", "avi", "mov", "mkv"])
if up and st.button("Analyser", type="primary"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
        f.write(up.read())
    c1, c2 = st.columns([3, 1])
    frame_slot = c1.empty()
    stat_slot = c2.empty()
    c2.subheader("Journal")
    log_slot = c2.empty()
    ev = process(f.name, params, yolo_name, use_pose, stride, frame_slot, stat_slot, log_slot)
    st.success(f"Terminé — {len(ev)} chute(s) détectée(s).")
elif not up:
    st.info("Charge une vidéo (marche normale, puis chute simulée) pour lancer la démo.")
