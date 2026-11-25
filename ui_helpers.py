"""
Shared UI helpers, cached data loaders, and formatting utilities for FallCare Admin Dashboard.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from backend.database import (
    get_all_cameras,
    get_all_incidents,
    get_all_residents,
    get_incident_counts,
    get_notifications,
    get_unread_notification_count,
)


@st.cache_data(ttl=5)
def load_incidents(limit: int = 300) -> List[Dict[str, Any]]:
    return get_all_incidents(limit=limit)


@st.cache_data(ttl=5)
def load_counts() -> Dict[str, int]:
    return get_incident_counts()


@st.cache_data(ttl=5)
def load_residents() -> List[Dict[str, Any]]:
    return get_all_residents()


@st.cache_data(ttl=5)
def load_cameras() -> List[Dict[str, Any]]:
    return get_all_cameras()


@st.cache_data(ttl=5)
def load_notifications(unread_only: bool = False, limit: int = 100) -> List[Dict[str, Any]]:
    return get_notifications(unread_only=unread_only, limit=limit)


@st.cache_data(ttl=5)
def load_unread_count() -> int:
    return get_unread_notification_count()


def clear_data_cache():
    load_incidents.clear()
    load_counts.clear()
    load_residents.clear()
    load_cameras.clear()
    load_notifications.clear()
    load_unread_count.clear()


STATUS_LABELS = {
    "EN_ATTENTE": "Pending",
    "CONFIRME": "Confirmed",
    "FAUSSE_ALERTE": "False Alarm",
    "RESOLU": "Resolved",
}


def format_status(status: str) -> str:
    return STATUS_LABELS.get(status, status)


def status_badge(status: str) -> str:
    mapping = {
        "EN_ATTENTE": ":orange-badge[:material/pending: Pending]",
        "CONFIRME": ":red-badge[:material/emergency: Confirmed]",
        "FAUSSE_ALERTE": ":gray-badge[:material/cancel: False Alarm]",
        "RESOLU": ":green-badge[:material/check_circle: Resolved]",
    }
    return mapping.get(status, f":gray-badge[{status}]")


def severity_badge(severity: str) -> str:
    sev = str(severity or "MEDIUM").upper()
    mapping = {
        "CRITICAL": ":red-badge[:material/error: Critical]",
        "HIGH": ":orange-badge[:material/warning: High]",
        "MEDIUM": ":blue-badge[:material/info: Medium]",
        "LOW": ":green-badge[:material/check: Low]",
    }
    return mapping.get(sev, f":blue-badge[{sev}]")


def camera_status_badge(status: str) -> str:
    st_up = str(status or "OFFLINE").upper()
    if st_up == "ACTIVE":
        return ":green-badge[:material/fiber_manual_record: Online]"
    if st_up == "STANDBY":
        return ":orange-badge[:material/pause_circle: Standby]"
    return ":red-badge[:material/videocam_off: Offline]"


def incidents_to_dataframe(incidents: List[Dict[str, Any]]) -> pd.DataFrame:
    if not incidents:
        return pd.DataFrame()
    df = pd.DataFrame(incidents)
    if "timestamp_wall" in df.columns:
        df["dt"] = pd.to_datetime(df["timestamp_wall"], errors="coerce")
        df["date"] = df["dt"].dt.date
    return df


def filter_df_by_date(
    df: pd.DataFrame,
    range_label: str,
    custom_start: Optional[datetime.date] = None,
    custom_end: Optional[datetime.date] = None,
) -> pd.DataFrame:
    if df.empty or "dt" not in df.columns:
        return df
    now = datetime.now()
    if range_label == "Today":
        return df[df["dt"].dt.date == now.date()]
    if range_label == "Last 7 Days":
        return df[df["dt"] >= (now - timedelta(days=7))]
    if range_label == "Last 30 Days":
        return df[df["dt"] >= (now - timedelta(days=30))]
    if range_label == "Custom Range" and custom_start and custom_end:
        return df[(df["dt"].dt.date >= custom_start) & (df["dt"].dt.date <= custom_end)]
    return df
