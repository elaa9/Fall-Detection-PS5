"""
database.py
===========
SQLite database layer for the Fall Detection system.

Table: incidents
  id            INTEGER PRIMARY KEY AUTOINCREMENT
  timestamp     TEXT      ISO-8601 datetime of real-world detection
  time_in_video REAL      seconds into the video where the fall occurred
  source        TEXT      camera / room label
  ratio         REAL      bounding-box width/height at detection
  angle         REAL      torso angle in degrees (NULL if unavailable)
  snapshot      TEXT      absolute path to the saved JPEG snapshot
  acknowledged  INTEGER   0 = pending, 1 = acknowledged
  notes         TEXT      optional admin notes (NULL by default)
"""

import sqlite3
import os
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fall_detection.db")


# ── Connection helper ─────────────────────────────────────────────────────

@contextmanager
def _get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row          # rows accessible as dicts
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# ── Schema creation ───────────────────────────────────────────────────────

def init_db():
    """Create tables if they don't exist. Safe to call every startup."""
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incidents (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp     TEXT    NOT NULL,
                time_in_video REAL,
                source        TEXT,
                ratio         REAL,
                angle         REAL,
                snapshot      TEXT,
                acknowledged  INTEGER NOT NULL DEFAULT 0,
                notes         TEXT
            )
        """)
        # Index for fast filtering by source / acknowledged status
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_source ON incidents (source)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_acked ON incidents (acknowledged)
        """)


# ── CRUD ──────────────────────────────────────────────────────────────────

def insert_incident(incident: dict) -> int:
    """
    Insert a new fall incident.

    Parameters
    ----------
    incident : dict with keys:
        timestamp, time_in_video, source, ratio, angle, snapshot

    Returns
    -------
    The new row's id (integer).
    """
    with _get_conn() as conn:
        cur = conn.execute("""
            INSERT INTO incidents
                (timestamp, time_in_video, source, ratio, angle, snapshot, acknowledged)
            VALUES (?, ?, ?, ?, ?, ?, 0)
        """, (
            incident.get("timestamp"),
            incident.get("time_in_video"),
            incident.get("source"),
            incident.get("ratio"),
            incident.get("angle"),
            incident.get("snapshot"),
        ))
        return cur.lastrowid


def get_all_incidents(limit: int = 500, source: str = None, acked: bool = None) -> list[dict]:
    """
    Fetch incidents, newest first.

    Parameters
    ----------
    limit  : maximum number of rows to return
    source : filter by camera/room label (None = all)
    acked  : True = acknowledged only, False = pending only, None = all
    """
    clauses = []
    params  = []

    if source is not None:
        clauses.append("source = ?")
        params.append(source)
    if acked is not None:
        clauses.append("acknowledged = ?")
        params.append(1 if acked else 0)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with _get_conn() as conn:
        rows = conn.execute(f"""
            SELECT * FROM incidents
            {where}
            ORDER BY id DESC
            LIMIT ?
        """, params).fetchall()
    return [dict(r) for r in rows]


def get_incident(incident_id: int) -> dict | None:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM incidents WHERE id = ?", (incident_id,)
        ).fetchone()
    return dict(row) if row else None


def acknowledge_incident(incident_id: int, notes: str = None):
    """Mark a single incident as acknowledged."""
    with _get_conn() as conn:
        conn.execute(
            "UPDATE incidents SET acknowledged = 1, notes = ? WHERE id = ?",
            (notes, incident_id)
        )


def acknowledge_all():
    """Acknowledge every pending incident."""
    with _get_conn() as conn:
        conn.execute("UPDATE incidents SET acknowledged = 1")


def delete_incident(incident_id: int):
    with _get_conn() as conn:
        conn.execute("DELETE FROM incidents WHERE id = ?", (incident_id,))


def clear_all_incidents():
    """Delete every incident (use with caution)."""
    with _get_conn() as conn:
        conn.execute("DELETE FROM incidents")


# ── Aggregation helpers for the statistics page ───────────────────────────

def count_by_source() -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT source, COUNT(*) as count
            FROM incidents
            GROUP BY source
            ORDER BY count DESC
        """).fetchall()
    return [dict(r) for r in rows]


def count_by_hour() -> list[dict]:
    """Return fall counts grouped by hour of day (0–23)."""
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT CAST(strftime('%H', timestamp) AS INTEGER) AS hour,
                   COUNT(*) as count
            FROM incidents
            GROUP BY hour
            ORDER BY hour
        """).fetchall()
    return [dict(r) for r in rows]


def count_by_day() -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute("""
            SELECT DATE(timestamp) AS day, COUNT(*) as count
            FROM incidents
            GROUP BY day
            ORDER BY day
        """).fetchall()
    return [dict(r) for r in rows]


def summary_stats() -> dict:
    """Return a quick summary dict for the KPI cards."""
    with _get_conn() as conn:
        total  = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        unacked = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE acknowledged = 0"
        ).fetchone()[0]
        sources = conn.execute(
            "SELECT COUNT(DISTINCT source) FROM incidents"
        ).fetchone()[0]
    return {
        "total"   : total,
        "unacked" : unacked,
        "acked"   : total - unacked,
        "sources" : sources,
    }


# ── Auto-initialise on import ─────────────────────────────────────────────
init_db()
