"""Backend package initialization."""
from .database import (
    init_db,
    get_db_connection,
    save_incident,
    update_incident_reasoning,
    update_incident_status,
    get_all_incidents,
    get_incident_counts,
    get_all_residents,
    add_resident,
    get_incidents_by_resident,
    EVIDENCE_DIR,
)
from .notifications import NotificationService, notification_service

__all__ = [
    "init_db",
    "get_db_connection",
    "save_incident",
    "update_incident_reasoning",
    "update_incident_status",
    "get_all_incidents",
    "get_incident_counts",
    "get_all_residents",
    "add_resident",
    "get_incidents_by_resident",
    "EVIDENCE_DIR",
    "NotificationService",
    "notification_service",
]
