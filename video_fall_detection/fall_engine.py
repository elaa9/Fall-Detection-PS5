"""
fall_engine.py  — video-based fall detection engine
=====================================================
Pipeline:  YOLO (person detect)
        → ZonePool (IoU-based tracking, survives ID reassignments)
        → Zone state machine (NORMAL → CANDIDATE → FALL)
        → SQLite via database.py
"""

import math
import os
import datetime
from collections import deque

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False

try:
    import mediapipe as mp
    MP_POSE    = mp.solutions.pose
    MP_DRAWING = mp.solutions.drawing_utils
    MP_OK      = True
except Exception:
    mp = MP_POSE = MP_DRAWING = None
    MP_OK = False

# ── Snapshots directory ───────────────────────────────────────────────────
SNAPSHOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

# ── Database layer ────────────────────────────────────────────────────────
from database import (
    insert_incident,
    get_all_incidents,
    clear_all_incidents,
    acknowledge_all,
    init_db,
)
init_db()

# Legacy shims so existing callers keep working
def load_incidents():       return get_all_incidents(limit=1000)
def save_incident(inc):     insert_incident(inc)
def clear_incidents():      clear_all_incidents()


# ══════════════════════════════════════════════════════════════════════════
#  IoU helper
# ══════════════════════════════════════════════════════════════════════════

def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / (ua + 1e-6)


# ══════════════════════════════════════════════════════════════════════════
#  Zone  (one per tracked person, matched by IoU not by ByteTrack ID)
# ══════════════════════════════════════════════════════════════════════════

class Zone:
    """
    Per-person fall state machine.

    States
    ------
    NORMAL     – standing / walking
    CANDIDATE  – suspicious posture detected
    FALL       – confirmed: either timer expired OR instant high-confidence

    Instant path: ratio >= INSTANT_THR AND centroid in bottom 40 % of frame
    → fires immediately, no confirm timer needed.
    """

    NORMAL      = "NORMAL"
    CANDIDATE   = "CANDIDATE"
    FALL        = "FALL"
    INSTANT_THR = 1.4          # ratio threshold for instant detection

    def __init__(self, params: dict, frame_h: int):
        self.p               = params
        self.frame_h         = frame_h
        self.hist            = deque()   # (t, cy, h, w, ratio)
        self.state           = self.NORMAL
        self.lying_since     = None
        self.candidate_since = None
        self.alerted         = False
        self.last_box        = None
        self.zone_id         = id(self)

    def update(self, t: float, box: tuple, angle):
        x1, y1, x2, y2 = box
        bw    = max(x2 - x1, 1.0)
        bh    = max(y2 - y1, 1.0)
        cy    = (y1 + y2) / 2.0
        ratio = bw / bh
        self.last_box = box

        self.hist.append((t, cy, bh, bw, ratio))
        while self.hist and t - self.hist[0][0] > 3.0:
            self.hist.popleft()

        # Signal 1 — centroid drop
        min_cy  = min(c for _, c, _, _, _ in self.hist)
        max_bh  = max(h for _, _, h, _, _ in self.hist)
        drop    = (cy - min_cy) / (max_bh + 1e-6)

        # Signal 2 — aspect ratio
        ratio_lying = ratio > self.p["aspect_thr"]

        # Signal 3 — torso angle (MediaPipe)
        angle_lying = (angle is not None and angle > self.p["angle_thr"])

        # Signal 4 — height shrink
        height_shrink = (bh < max_bh * 0.55) if len(self.hist) > 4 else False

        # Signal 5 — floor proximity
        on_floor = (cy > self.frame_h * 0.60)

        # Instant: very wide + on floor
        instant = (ratio >= self.INSTANT_THR and on_floor)

        # Lying?
        lying = ratio_lying or angle_lying
        if lying:
            self.lying_since = self.lying_since or t
        else:
            self.lying_since = None

        # ── Transitions ───────────────────────────────────────────────────
        if self.state == self.NORMAL:
            if instant:
                self.state = self.FALL
            elif lying or drop > self.p["drop_thr"] or height_shrink:
                self.state           = self.CANDIDATE
                self.candidate_since = t

        elif self.state == self.CANDIDATE:
            if instant:
                self.state = self.FALL
            elif not lying and not height_shrink:
                if t - (self.candidate_since or t) > 0.4:
                    self.state           = self.NORMAL
                    self.candidate_since = None
            else:
                time_down = t - (self.lying_since or self.candidate_since or t)
                if time_down >= self.p["confirm_s"]:
                    self.state = self.FALL

        elif self.state == self.FALL:
            if not lying and not height_shrink and not instant:
                self.state   = self.NORMAL
                self.alerted = False

        return {
            "ratio"        : round(ratio,  3),
            "angle"        : round(angle,  1) if angle is not None else None,
            "drop"         : round(drop,   3),
            "lying"        : lying,
            "on_floor"     : on_floor,
            "instant"      : instant,
            "height_shrink": height_shrink,
        }


# ══════════════════════════════════════════════════════════════════════════
#  ZonePool  (matches new detections to existing zones by IoU)
# ══════════════════════════════════════════════════════════════════════════

class ZonePool:
    IOU_MATCH = 0.25
    MAX_AGE   = 2.0

    def __init__(self, params: dict, frame_h: int):
        self.params  = params
        self.frame_h = frame_h
        self.zones   = []   # list of [Zone, last_seen_t]

    def update(self, t: float, boxes: list, angles: list):
        matched = set()
        results = []

        for box, angle in zip(boxes, angles):
            best_z   = None
            best_iou = self.IOU_MATCH

            for entry in self.zones:
                z = entry[0]
                if z in matched or z.last_box is None:
                    continue
                iou = _iou(box, z.last_box)
                if iou > best_iou:
                    best_iou = iou
                    best_z   = z

            if best_z is None:
                best_z = Zone(self.params, self.frame_h)
                self.zones.append([best_z, t])

            matched.add(best_z)
            info = best_z.update(t, box, angle)

            for entry in self.zones:
                if entry[0] is best_z:
                    entry[1] = t

            results.append((best_z, box, info))

        # Remove stale zones
        self.zones = [e for e in self.zones if t - e[1] < self.MAX_AGE]
        return results


# ══════════════════════════════════════════════════════════════════════════
#  Pose helper
# ══════════════════════════════════════════════════════════════════════════

def torso_angle(landmarks, w: int, h: int):
    if not MP_OK:
        return None
    L   = MP_POSE.PoseLandmark
    pts = [landmarks[i] for i in (
        L.LEFT_SHOULDER, L.RIGHT_SHOULDER, L.LEFT_HIP, L.RIGHT_HIP
    )]
    if any(p.visibility < 0.25 for p in pts):
        return None
    sh  = np.array([(pts[0].x + pts[1].x) / 2 * w,
                    (pts[0].y + pts[1].y) / 2 * h])
    hip = np.array([(pts[2].x + pts[3].x) / 2 * w,
                    (pts[2].y + pts[3].y) / 2 * h])
    dx, dy = abs(sh[0] - hip[0]), abs(sh[1] - hip[1])
    return math.degrees(math.atan2(dx, dy + 1e-6))


# ══════════════════════════════════════════════════════════════════════════
#  Drawing helpers
# ══════════════════════════════════════════════════════════════════════════

STATE_COLORS = {
    Zone.NORMAL    : (0,  200,  0),
    Zone.CANDIDATE : (0,  165, 255),
    Zone.FALL      : (0,    0, 255),
}
LABEL_BG = {
    Zone.NORMAL    : (0,  140,  0),
    Zone.CANDIDATE : (0,  120, 190),
    Zone.FALL      : (160,   0,  0),
}


def _draw_label(frame, text, x, y, bg):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 6, y + 4), bg, -1)
    cv2.putText(frame, text, (x + 3, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)


# ══════════════════════════════════════════════════════════════════════════
#  Main processing function
# ══════════════════════════════════════════════════════════════════════════

def process_video(
    video_path   : str,
    params       : dict,
    yolo_name    : str  = "yolo11n.pt",
    use_pose     : bool = True,
    stride       : int  = 1,
    source_label : str  = "Camera 1",
    on_frame             = None,
    on_fall              = None,
    stop_flag            = None,
) -> list:

    if not YOLO_OK:
        raise ImportError("ultralytics not installed.")

    model   = YOLO(yolo_name)
    cap     = cv2.VideoCapture(video_path)
    fps     = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pose = (
        MP_POSE.Pose(static_image_mode=True, model_complexity=1)
        if (use_pose and MP_OK) else None
    )

    pool      = ZonePool(params, frame_h)
    incidents = []
    idx       = 0

    while cap.isOpened():
        if stop_flag and stop_flag():
            break

        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride != 0:
            continue

        t         = idx / fps
        progress  = min(idx / total, 1.0)
        any_fall  = False
        n_persons = 0

        # ── YOLO + ByteTrack ──────────────────────────────────────────────
        results = model.track(
            frame, persist=True, classes=[0],
            tracker="bytetrack.yaml", verbose=False,
        )[0]

        boxes_raw  = []
        angles_raw = []

        if results.boxes is not None and results.boxes.id is not None:
            raw_boxes = results.boxes.xyxy.cpu().numpy()
            n_persons = len(raw_boxes)

            for box in raw_boxes:
                x1, y1, x2, y2 = [int(v) for v in box]

                # Pose estimation
                angle = None
                if pose is not None:
                    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
                    if crop.size > 0:
                        pr = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        if pr.pose_landmarks:
                            ch, cw = crop.shape[:2]
                            angle  = torso_angle(pr.pose_landmarks.landmark, cw, ch)
                            if MP_DRAWING:
                                MP_DRAWING.draw_landmarks(
                                    crop, pr.pose_landmarks, MP_POSE.POSE_CONNECTIONS,
                                    landmark_drawing_spec=MP_DRAWING.DrawingSpec(
                                        color=(0, 255, 255), thickness=1, circle_radius=2
                                    ),
                                )
                boxes_raw.append((x1, y1, x2, y2))
                angles_raw.append(angle)

        # ── Zone pool update ──────────────────────────────────────────────
        zone_results = pool.update(t, boxes_raw, angles_raw)

        for zone, box, info in zone_results:
            x1, y1, x2, y2 = box
            color = STATE_COLORS[zone.state]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            state_txt = {
                Zone.NORMAL    : "Normal",
                Zone.CANDIDATE : "Suspect",
                Zone.FALL      : "FALL",
            }[zone.state]

            lbl = f"{state_txt}  r={info['ratio']:.2f}"
            if info["angle"] is not None:
                lbl += f"  a={info['angle']:.0f}deg"
            if info.get("instant"):
                lbl += "  [!]"
            _draw_label(frame, lbl, x1, max(y1 - 8, 20), LABEL_BG[zone.state])

            # ── Fire alert on new FALL ────────────────────────────────────
            if zone.state == Zone.FALL and not zone.alerted:
                zone.alerted = True
                any_fall     = True
                now          = datetime.datetime.now()

                snap_name = f"{now.strftime('%Y%m%d_%H%M%S')}_z{zone.zone_id % 9999}.jpg"
                snap_path = os.path.join(SNAPSHOTS_DIR, snap_name)
                cv2.imwrite(snap_path, frame)

                incident = {
                    "timestamp"    : now.isoformat(timespec="seconds"),
                    "time_in_video": round(t, 2),
                    "source"       : source_label,
                    "ratio"        : info["ratio"],
                    "angle"        : info["angle"],
                    "snapshot"     : snap_path,
                }
                new_id = insert_incident(incident)
                incident["id"] = new_id
                incidents.append(incident)

                if on_fall:
                    on_fall(incident)

            if zone.state == Zone.FALL:
                any_fall = True

        # ── Overlay ───────────────────────────────────────────────────────
        if any_fall:
            h_f, w_f = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w_f - 1, h_f - 1), (0, 0, 255), 10)
            cv2.putText(frame, "FALL DETECTED",
                        (10, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)

        cv2.putText(
            frame,
            f"{source_label}  t={t:.1f}s  {n_persons} person(s)",
            (8, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1,
        )

        if on_frame:
            on_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), {
                "progress" : progress,
                "any_fall" : any_fall,
                "n_persons": n_persons,
                "t"        : t,
            })

    cap.release()
    if pose:
        pose.close()

    return incidents
