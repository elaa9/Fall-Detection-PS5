"""
SQLite Database Layer for Elderly Care Fall Monitoring System.
Stores residents, camera configurations, persistent incident records, and notifications.
"""

from datetime import datetime
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fall_monitoring.db")
EVIDENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evidence")
LIVE_STATE_PATH = os.path.join(EVIDENCE_DIR, "live_state.json")
LIVE_FRAME_PATH = os.path.join(EVIDENCE_DIR, "live_feed.jpg")


def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(EVIDENCE_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, definition: str):
    cursor.execute(f"PRAGMA table_info({table})")
    existing = {row[1] for row in cursor.fetchall()}
    if column not in existing:
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    """Initializes database schema, safe migrations, and default records."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Table: Residents
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS residents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER,
            room TEXT NOT NULL UNIQUE,
            emergency_contact TEXT,
            contact_phone TEXT,
            medical_notes TEXT,
            caregiver TEXT DEFAULT 'Équipe Soignante',
            status TEXT DEFAULT 'ACTIVE',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    _ensure_column(cursor, "residents", "caregiver", "TEXT DEFAULT 'Équipe Soignante'")
    _ensure_column(cursor, "residents", "status", "TEXT DEFAULT 'ACTIVE'")

    # Table: Cameras
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cameras (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            room TEXT NOT NULL,
            status TEXT DEFAULT 'ACTIVE',
            source_type TEXT DEFAULT 'WEBCAM',
            room_type TEXT DEFAULT 'Chambre',
            last_activity TIMESTAMP
        )
    """)
    _ensure_column(cursor, "cameras", "room_type", "TEXT DEFAULT 'Chambre'")
    _ensure_column(cursor, "cameras", "last_activity", "TIMESTAMP")

    # Table: Incidents
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL UNIQUE,
            timestamp_video REAL,
            timestamp_wall TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            camera_id TEXT DEFAULT 'CAM-01',
            room TEXT DEFAULT 'Chambre 102',
            track_id INTEGER,
            resident_id INTEGER,
            fall_score REAL,
            person_detection_conf REAL,
            posture_transition TEXT,
            ground_position_duration REAL,
            torso_angle REAL,
            aspect_ratio REAL,
            risk_level TEXT DEFAULT 'HIGH',
            qwen_classification TEXT,
            qwen_reasoning TEXT,
            recommended_action TEXT,
            status TEXT DEFAULT 'EN_ATTENTE',
            admin_notes TEXT,
            snapshot_path TEXT,
            email_notified INTEGER DEFAULT 0,
            verified_at TIMESTAMP,
            resolved_at TIMESTAMP,
            history_json TEXT,
            FOREIGN KEY (resident_id) REFERENCES residents (id)
        )
    """)
    _ensure_column(cursor, "incidents", "verified_at", "TIMESTAMP")
    _ensure_column(cursor, "incidents", "resolved_at", "TIMESTAMP")
    _ensure_column(cursor, "incidents", "history_json", "TEXT")

    # Table: Notifications
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            category TEXT DEFAULT 'FALL_ALERT',
            severity TEXT DEFAULT 'HIGH',
            is_read INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Insert default resident records if table is empty
    cursor.execute("SELECT COUNT(*) FROM residents")
    if cursor.fetchone()[0] == 0:
        cursor.executemany("""
            INSERT INTO residents (name, age, room, emergency_contact, contact_phone, medical_notes, caregiver, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ("Mme. Jeanne Dupont", 84, "Chambre 102", "Fils: Marc Dupont", "06 12 34 56 78",
             "Mobilité réduite, antécédent AVC léger, arthrose sévère.", "Elaa Hmida", "ACTIVE"),
            ("M. Robert Martin", 79, "Chambre 104", "Fille: Sophie Martin", "06 98 76 54 32",
             "Trouble de l'équilibre, port d'une canne recommandé.", "Inf. Karim Haddad", "ACTIVE"),
            ("Mme. Fatma Ben Salem", 82, "Chambre 106", "Neveu: Karim Ben Salem", "06 55 44 33 22",
             "Ostéoporose, surveillance accrue lors des transferts lit-fauteuil.", "Inf. Leila Trabelsi", "UNDER_OBSERVATION"),
        ])

    # Insert default cameras if empty
    cursor.execute("SELECT COUNT(*) FROM cameras")
    if cursor.fetchone()[0] == 0:
        cursor.executemany("""
            INSERT INTO cameras (id, name, room, status, source_type, room_type, last_activity)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, [
            ("CAM-01", "Caméra Salon / Chambre 102", "Chambre 102", "ACTIVE", "LOCAL", "Chambre"),
            ("CAM-02", "Caméra Chambre 104", "Chambre 104", "STANDBY", "RTSP", "Chambre"),
            ("CAM-03", "Caméra Couloir Principal", "Couloir Nord", "OFFLINE", "RTSP", "Couloir"),
        ])

    conn.commit()
    conn.close()


def _append_history_entry(existing_json: Optional[str], action: str, actor: str, details: str = "") -> str:
    try:
        entries = json.loads(existing_json) if existing_json else []
    except Exception:
        entries = []
    entries.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "actor": actor,
        "details": details,
    })
    return json.dumps(entries, ensure_ascii=False)


def save_incident(
    event_id: str,
    timestamp_video: float,
    track_id: int,
    fall_score: float,
    person_detection_conf: float,
    posture_transition: str,
    ground_position_duration: float,
    torso_angle: Optional[float],
    aspect_ratio: float,
    risk_level: str = "HIGH",
    qwen_classification: str = "possible_fall",
    qwen_reasoning: str = "",
    recommended_action: str = "",
    camera_id: str = "CAM-01",
    room: str = "Chambre 102",
    resident_id: Optional[int] = None,
    snapshot_path: Optional[str] = None,
) -> int:
    """Inserts a new incident into persistent SQLite storage and logs an unread notification."""
    conn = get_db_connection()
    cursor = conn.cursor()

    if resident_id is None:
        cursor.execute("SELECT id FROM residents WHERE room = ?", (room,))
        res_row = cursor.fetchone()
        if res_row:
            resident_id = res_row["id"]

    history_json = _append_history_entry(
        None, "DETECTION", camera_id,
        f"Chute détectée (score {fall_score:.2f}, transition {posture_transition})"
    )

    cursor.execute("""
        INSERT OR REPLACE INTO incidents (
            event_id, timestamp_video, camera_id, room, track_id, resident_id,
            fall_score, person_detection_conf, posture_transition,
            ground_position_duration, torso_angle, aspect_ratio,
            risk_level, qwen_classification, qwen_reasoning, recommended_action,
            snapshot_path, history_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_id, timestamp_video, camera_id, room, track_id, resident_id,
        fall_score, person_detection_conf, posture_transition,
        ground_position_duration, torso_angle, aspect_ratio,
        risk_level, qwen_classification, qwen_reasoning, recommended_action,
        snapshot_path, history_json
    ))
    incident_id = cursor.lastrowid

    # Record persistent notification
    cursor.execute("""
        INSERT INTO notifications (event_id, title, message, category, severity, is_read)
        VALUES (?, ?, ?, ?, ?, 0)
    """, (
        event_id,
        f"Fall detected in {room}",
        f"Incident {event_id} detected by {camera_id} (score {fall_score:.2f}).",
        "FALL_ALERT",
        risk_level.upper(),
    ))

    # Update camera last activity
    cursor.execute(
        "UPDATE cameras SET last_activity = CURRENT_TIMESTAMP, status = 'ACTIVE' WHERE id = ?",
        (camera_id.split(" ")[0],),
    )

    conn.commit()
    conn.close()
    return incident_id


def update_incident_reasoning(
    event_id: str,
    classification: str,
    risk_level: str,
    reasoning: str,
    recommended_action: str,
):
    """Updates background AI analysis on an existing incident."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE incidents SET
            qwen_classification = ?,
            risk_level = ?,
            qwen_reasoning = ?,
            recommended_action = ?
        WHERE event_id = ?
    """, (classification, risk_level, reasoning, recommended_action, event_id))
    conn.commit()
    conn.close()


def update_incident_status(incident_id: int, status: str, admin_notes: str = "", actor: str = "Administrator"):
    """Updates verification status and appends to audit history."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT event_id, status, history_json FROM incidents WHERE id = ?", (incident_id,))
    row = cursor.fetchone()
    existing_history = row["history_json"] if row else None
    new_history = _append_history_entry(existing_history, f"STATUS -> {status}", actor, admin_notes)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if status in ("CONFIRME", "FAUSSE_ALERTE"):
        cursor.execute("""
            UPDATE incidents SET status = ?, admin_notes = ?, verified_at = COALESCE(verified_at, ?), history_json = ?
            WHERE id = ?
        """, (status, admin_notes, now_str, new_history, incident_id))
    elif status == "RESOLU":
        cursor.execute("""
            UPDATE incidents SET status = ?, admin_notes = ?,
                verified_at = COALESCE(verified_at, ?), resolved_at = ?, history_json = ?
            WHERE id = ?
        """, (status, admin_notes, now_str, now_str, new_history, incident_id))
    else:
        cursor.execute("""
            UPDATE incidents SET status = ?, admin_notes = ?, history_json = ?
            WHERE id = ?
        """, (status, admin_notes, new_history, incident_id))

    if row and status == "CONFIRME":
        cursor.execute("""
            INSERT INTO notifications (event_id, title, message, category, severity, is_read)
            VALUES (?, ?, ?, 'CONFIRMED', 'HIGH', 0)
        """, (row["event_id"], f"Incident #{incident_id} confirmed", admin_notes or "Confirmed by administrator."))

    conn.commit()
    conn.close()


def delete_incident(incident_id: int) -> bool:
    """Deletes an incident, its linked notifications, and its snapshot file if present."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT event_id, snapshot_path FROM incidents WHERE id = ?", (incident_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return False

    event_id = row["event_id"]
    snapshot_path = row["snapshot_path"]

    if event_id:
        cursor.execute("DELETE FROM notifications WHERE event_id = ?", (event_id,))
    cursor.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))
    conn.commit()
    conn.close()

    if snapshot_path and os.path.exists(snapshot_path):
        try:
            os.remove(snapshot_path)
        except OSError:
            pass
    return True


def delete_all_incidents() -> int:
    """Deletes all incidents, their linked notifications, and snapshot files."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT snapshot_path FROM incidents WHERE snapshot_path IS NOT NULL")
    snapshots = [r["snapshot_path"] for r in cursor.fetchall()]

    cursor.execute("DELETE FROM notifications WHERE event_id IS NOT NULL")
    cursor.execute("DELETE FROM incidents")
    deleted_count = cursor.rowcount
    conn.commit()
    conn.close()

    for path in snapshots:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
    return deleted_count


def get_all_incidents(status_filter: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    """Retrieves incidents with resident details."""
    conn = get_db_connection()
    cursor = conn.cursor()
    query = """
        SELECT i.*, r.name as resident_name, r.age as resident_age,
               r.emergency_contact, r.contact_phone, r.caregiver as resident_caregiver
        FROM incidents i
        LEFT JOIN residents r ON i.resident_id = r.id
    """
    params: List[Any] = []
    if status_filter and status_filter != "TOUS":
        query += " WHERE i.status = ?"
        params.append(status_filter)
    query += " ORDER BY i.id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_incident_by_id(incident_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT i.*, r.name as resident_name, r.age as resident_age,
               r.emergency_contact, r.contact_phone, r.medical_notes as resident_medical_notes,
               r.caregiver as resident_caregiver
        FROM incidents i
        LEFT JOIN residents r ON i.resident_id = r.id
        WHERE i.id = ?
    """, (incident_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_incident_counts() -> Dict[str, int]:
    """Returns aggregated KPI stats."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM incidents")
    total = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM incidents WHERE status = 'EN_ATTENTE'")
    pending = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM incidents WHERE status = 'CONFIRME'")
    confirmed = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM incidents WHERE status = 'FAUSSE_ALERTE'")
    false_alarms = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM incidents WHERE status = 'RESOLU'")
    resolved = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM incidents WHERE date(timestamp_wall) = date('now', 'localtime')")
    today = cursor.fetchone()[0]
    conn.close()
    return {
        "total": total,
        "pending": pending,
        "confirmed": confirmed,
        "false_alarms": false_alarms,
        "resolved": resolved,
        "today": today,
    }


def get_all_residents() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT r.*, COUNT(i.id) as incident_count
        FROM residents r
        LEFT JOIN incidents i ON r.id = i.resident_id
        GROUP BY r.id
        ORDER BY r.room ASC
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def add_resident(
    name: str,
    age: int,
    room: str,
    emergency_contact: str,
    phone: str,
    medical_notes: str,
    caregiver: str = "Équipe Soignante",
    status: str = "ACTIVE",
):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO residents (name, age, room, emergency_contact, contact_phone, medical_notes, caregiver, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (name, age, room, emergency_contact, phone, medical_notes, caregiver, status))
    conn.commit()
    conn.close()


def update_resident(
    resident_id: int,
    name: str,
    age: int,
    room: str,
    emergency_contact: str,
    phone: str,
    medical_notes: str,
    caregiver: str,
    status: str,
):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE residents
        SET name = ?, age = ?, room = ?, emergency_contact = ?, contact_phone = ?,
            medical_notes = ?, caregiver = ?, status = ?
        WHERE id = ?
    """, (name, age, room, emergency_contact, phone, medical_notes, caregiver, status, resident_id))
    conn.commit()
    conn.close()


def get_incidents_by_resident(resident_id: int) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM incidents WHERE resident_id = ? ORDER BY id DESC", (resident_id,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_all_cameras() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT c.*, r.name as resident_name, r.id as resident_id
        FROM cameras c
        LEFT JOIN residents r ON c.room = r.room
        ORDER BY c.id ASC
    """)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def upsert_camera(cam_id: str, name: str, room: str, status: str, source_type: str, room_type: str = "Chambre"):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO cameras (id, name, room, status, source_type, room_type, last_activity)
        VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            room = excluded.room,
            status = excluded.status,
            source_type = excluded.source_type,
            room_type = excluded.room_type,
            last_activity = CURRENT_TIMESTAMP
    """, (cam_id, name, room, status, source_type, room_type))
    conn.commit()
    conn.close()


def get_notifications(unread_only: bool = False, limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    q = "SELECT * FROM notifications"
    if unread_only:
        q += " WHERE is_read = 0"
    q += " ORDER BY id DESC LIMIT ?"
    cursor.execute(q, (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_unread_notification_count() -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM notifications WHERE is_read = 0")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def mark_notification_read(notif_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE notifications SET is_read = 1 WHERE id = ?", (notif_id,))
    conn.commit()
    conn.close()


def mark_all_notifications_read():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE notifications SET is_read = 1 WHERE is_read = 0")
    conn.commit()
    conn.close()


def write_live_state(
    camera_id: str,
    room: str,
    resident_name: str,
    person_count: int,
    any_fall: bool,
    status: str = "STREAMING",
    frame_bgr: Any = None,
):
    """Persists lightweight live monitoring state from app.py for admin_dashboard.py."""
    try:
        os.makedirs(EVIDENCE_DIR, exist_ok=True)
        if frame_bgr is not None:
            import cv2
            cv2.imwrite(LIVE_FRAME_PATH, frame_bgr)
        state = {
            "camera_id": camera_id,
            "room": room,
            "resident_name": resident_name,
            "person_count": person_count,
            "any_fall": any_fall,
            "status": status,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "updated_ts": datetime.now().timestamp(),
        }
        with open(LIVE_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
    except Exception:
        pass


def read_live_state() -> Optional[Dict[str, Any]]:
    """Reads latest live monitoring state produced by app.py."""
    try:
        if not os.path.exists(LIVE_STATE_PATH):
            return None
        with open(LIVE_STATE_PATH, "r", encoding="utf-8") as f:
            state = json.load(f)
        age = datetime.now().timestamp() - float(state.get("updated_ts", 0))
        state["is_live"] = age < 10.0 and state.get("status") == "STREAMING"
        return state
    except Exception:
        return None


# Initialize database automatically upon import
init_db()
