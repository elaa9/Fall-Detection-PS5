"""
SQLite Database Layer for Elderly Care Fall Monitoring System.
Stores residents, camera configurations, and persistent incident records.
"""

from datetime import datetime
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fall_monitoring.db")
EVIDENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "evidence")


def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(EVIDENCE_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes database schema and default elderly residents."""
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
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Table: Cameras
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cameras (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            room TEXT NOT NULL,
            status TEXT DEFAULT 'ACTIVE',
            source_type TEXT DEFAULT 'WEBCAM'
        )
    """)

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
            FOREIGN KEY (resident_id) REFERENCES residents (id)
        )
    """)

    # Insert default resident records for demonstration if table is empty
    cursor.execute("SELECT COUNT(*) FROM residents")
    if cursor.fetchone()[0] == 0:
        cursor.executemany("""
            INSERT INTO residents (name, age, room, emergency_contact, contact_phone, medical_notes)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            ("Mme. Jeanne Dupont", 84, "Chambre 102", "Fils: Marc Dupont", "06 12 34 56 78", "Mobilité réduite, antécédent AVC léger, arthrose sévère."),
            ("M. Robert Martin", 79, "Chambre 104", "Fille: Sophie Martin", "06 98 76 54 32", "Trouble de l'équilibre, port d'une canne recommandé."),
            ("Mme. Fatma Ben Salem", 82, "Chambre 106", "Neveu: Karim Ben Salem", "06 55 44 33 22", "Ostéoporose, surveillance accrue lors des transferts lit-fauteuil."),
        ])

    # Insert default cameras
    cursor.execute("SELECT COUNT(*) FROM cameras")
    if cursor.fetchone()[0] == 0:
        cursor.executemany("""
            INSERT INTO cameras (id, name, room, status, source_type)
            VALUES (?, ?, ?, ?, ?)
        """, [
            ("CAM-01", "Caméra Principale - Salon", "Chambre 102", "ACTIVE", "LOCAL"),
            ("CAM-02", "Caméra Chambre - Nuit", "Chambre 104", "STANDBY", "RTSP"),
        ])

    conn.commit()
    conn.close()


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
    """Inserts a new incident into persistent SQLite storage."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Try automatic resident association if resident_id not provided
    if resident_id is None:
        cursor.execute("SELECT id FROM residents WHERE room = ?", (room,))
        res_row = cursor.fetchone()
        if res_row:
            resident_id = res_row["id"]

    cursor.execute("""
        INSERT OR REPLACE INTO incidents (
            event_id, timestamp_video, camera_id, room, track_id, resident_id,
            fall_score, person_detection_conf, posture_transition,
            ground_position_duration, torso_angle, aspect_ratio,
            risk_level, qwen_classification, qwen_reasoning, recommended_action,
            snapshot_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_id, timestamp_video, camera_id, room, track_id, resident_id,
        fall_score, person_detection_conf, posture_transition,
        ground_position_duration, torso_angle, aspect_ratio,
        risk_level, qwen_classification, qwen_reasoning, recommended_action,
        snapshot_path
    ))
    conn.commit()
    incident_id = cursor.lastrowid
    conn.close()
    return incident_id


def update_incident_reasoning(
    event_id: str,
    classification: str,
    risk_level: str,
    reasoning: str,
    recommended_action: str,
):
    """Updates Qwen's completed background analysis on an existing incident."""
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


def update_incident_status(incident_id: int, status: str, admin_notes: str = ""):
    """Updates verification status: CONFIRME, FAUSSE_ALERTE, RESOLU."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE incidents SET status = ?, admin_notes = ? WHERE id = ?
    """, (status, admin_notes, incident_id))
    conn.commit()
    conn.close()


def get_all_incidents(status_filter: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieves all incidents with resident details."""
    conn = get_db_connection()
    cursor = conn.cursor()
    query = """
        SELECT i.*, r.name as resident_name, r.age as resident_age, r.emergency_contact, r.contact_phone
        FROM incidents i
        LEFT JOIN residents r ON i.resident_id = r.id
    """
    params = []
    if status_filter and status_filter != "TOUS":
        query += " WHERE i.status = ?"
        params.append(status_filter)
    query += " ORDER BY i.id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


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
    conn.close()
    return {
        "total": total,
        "pending": pending,
        "confirmed": confirmed,
        "false_alarms": false_alarms,
        "resolved": resolved,
    }


def get_all_residents() -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM residents ORDER BY room ASC")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def add_resident(name: str, age: int, room: str, emergency_contact: str, phone: str, medical_notes: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO residents (name, age, room, emergency_contact, contact_phone, medical_notes)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (name, age, room, emergency_contact, phone, medical_notes))
    conn.commit()
    conn.close()


def get_incidents_by_resident(resident_id: int) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM incidents WHERE resident_id = ? ORDER BY id DESC", (resident_id,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


# Initialize database automatically upon import
init_db()
