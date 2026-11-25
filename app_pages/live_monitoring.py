"""
Live Monitoring — Real-time camera feed & telemetry synced from app.py.
"""

import os
import streamlit as st

from backend.database import LIVE_FRAME_PATH, read_live_state
from ui_helpers import camera_status_badge, load_cameras, load_incidents

st.subheader("Real-Time Camera Supervision", anchor=False)

top_l, top_r = st.columns([8, 4], vertical_alignment="center")
with top_l:
    auto_live = st.toggle("Live auto-refresh (2s)", value=True, key="live_auto_toggle")
with top_r:
    st.link_button(
        "Open Camera Controller (:8501)",
        "http://localhost:8501",
        icon=":material/videocam:",
        type="primary",
        width="stretch",
    )


@st.fragment(run_every=2 if auto_live else None)
def render_live_monitor():
    live = read_live_state()
    cameras = load_cameras()
    recent_incidents = load_incidents(limit=5)
    latest_pending = next((i for i in recent_incidents if i.get("status") == "EN_ATTENTE"), None)

    is_streaming = bool(live and live.get("is_live"))

    # Alert banner if fall detected live or pending incident just occurred
    if is_streaming and live.get("any_fall"):
        st.error(
            f"FALL ALERT DETECTED — {live.get('room', 'Unknown Room')} ({live.get('resident_name') or 'Resident'})",
            icon=":material/emergency:",
        )
    elif latest_pending:
        a1, a2 = st.columns([9, 3], vertical_alignment="center")
        with a1:
            st.warning(
                f"Active unverified incident: {latest_pending['event_id']} in {latest_pending['room']}",
                icon=":material/warning:",
            )
        with a2:
            if st.button("Open Incident", icon=":material/open_in_new:", key="live_open_pending", width="stretch"):
                st.session_state["selected_incident_id"] = latest_pending["id"]
                st.switch_page("app_pages/incidents.py")

    col_feed, col_meta = st.columns([8, 4])

    with col_feed:
        with st.container(border=True):
            if is_streaming and os.path.exists(LIVE_FRAME_PATH):
                st.markdown(
                    f"**{live.get('camera_id', 'CAM-01')}** — {live.get('room', '—')}  "
                    f":green-badge[:material/fiber_manual_record: LIVE]"
                )
                st.image(
                    LIVE_FRAME_PATH,
                    width="stretch",
                    alt=f"Live camera feed from {live.get('camera_id', 'CAM-01')}",
                )
                st.caption(f"Last frame update: {live.get('updated_at', '—')}")
            elif os.path.exists(LIVE_FRAME_PATH) and live:
                st.markdown(
                    f"**{live.get('camera_id', 'CAM-01')}** — {live.get('room', '—')}  "
                    f":orange-badge[:material/pause_circle: Stream Idle]"
                )
                st.image(
                    LIVE_FRAME_PATH,
                    width="stretch",
                    alt="Last captured camera frame",
                )
                st.caption(f"Stream stopped. Last activity: {live.get('updated_at', '—')}. Start monitoring in Camera Controller (:8501).")
            else:
                st.info(
                    "No active stream detected. Launch a video or webcam stream from the Camera Controller (Port 8501) to view the live feed here.",
                    icon=":material/videocam_off:",
                )

    with col_meta:
        with st.container(border=True):
            st.markdown("**Stream Telemetry**")
            if live:
                st.markdown(f"**Camera:** `{live.get('camera_id', 'CAM-01')}`")
                st.markdown(f"**Assigned Room:** {live.get('room', '—')}")
                st.markdown(f"**Resident:** {live.get('resident_name') or 'Unassigned'}")
                conn_badge = ":green-badge[Connected]" if is_streaming else ":gray-badge[Standby]"
                st.markdown(f"**Connectivity:** {conn_badge}")
                st.metric("Tracked Persons", live.get("person_count", 0), border=True)
            else:
                st.caption("Waiting for telemetry from `app.py`...")

        with st.container(border=True):
            st.markdown("**Registered Cameras**")
            if not cameras:
                st.caption("No cameras configured.")
            else:
                for cam in cameras:
                    cam_id = cam["id"]
                    badge = camera_status_badge(
                        "ACTIVE" if (is_streaming and live and live.get("camera_id") == cam_id) else cam.get("status", "OFFLINE")
                    )
                    st.markdown(f"**{cam['name']}** (`{cam_id}`)  \n{cam['room']} · {badge}")


render_live_monitor()
