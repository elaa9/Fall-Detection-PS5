"""
Rooms & Cameras — Room coverage, camera connectivity, and assignments.
"""

import pandas as pd
import streamlit as st

from backend.database import read_live_state, upsert_camera
from ui_helpers import camera_status_badge, clear_data_cache, load_cameras, load_residents

cameras = load_cameras()
residents = load_residents()
live = read_live_state()

active_count = sum(1 for c in cameras if str(c.get("status", "")).upper() == "ACTIVE")
standby_count = sum(1 for c in cameras if str(c.get("status", "")).upper() == "STANDBY")
offline_count = sum(1 for c in cameras if str(c.get("status", "")).upper() == "OFFLINE")

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Total Cameras", len(cameras), border=True)
with k2:
    st.metric("Online", active_count, border=True)
with k3:
    st.metric("Standby", standby_count, border=True)
with k4:
    st.metric("Offline", offline_count, border=True)

col_list, col_manage = st.columns([8, 4])

with col_list:
    st.subheader("Room & Camera Directory", anchor=False)
    if not cameras:
        with st.container(border=True):
            st.info("No cameras configured yet.", icon=":material/videocam_off:")
    else:
        for cam in cameras:
            is_live_cam = bool(live and live.get("is_live") and live.get("camera_id") == cam["id"])
            eff_status = "ACTIVE" if is_live_cam else cam.get("status", "OFFLINE")
            with st.container(border=True):
                c1, c2, c3 = st.columns([5, 4, 3], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{cam['room']}** · {cam.get('room_type') or 'Chambre'}")
                    st.caption(f"Camera: `{cam['id']}` — {cam['name']} ({cam.get('source_type', 'LOCAL')})")
                with c2:
                    st.markdown(f"**Resident:** {cam.get('resident_name') or 'Unassigned'}")
                    last_act = live.get("updated_at") if is_live_cam else (cam.get("last_activity") or "—")
                    st.caption(f"Last activity: {last_act}")
                with c3:
                    st.markdown(camera_status_badge(eff_status))
                    if is_live_cam:
                        if st.button("View Live", icon=":material/visibility:", key=f"cam_live_{cam['id']}", width="stretch"):
                            st.switch_page("app_pages/live_monitoring.py")

with col_manage:
    with st.container(border=True):
        st.subheader("Configure Camera", anchor=False)
        room_choices = sorted({r["room"] for r in residents} | {"Couloir Nord", "Salon Commun", "Chambre 102"})
        with st.form("camera_upsert_form"):
            cam_id = st.text_input("Camera ID *", placeholder="e.g. CAM-04")
            cam_name = st.text_input("Camera Name *", placeholder="e.g. Caméra Chambre 108")
            cam_room = st.selectbox("Assigned Room", room_choices)
            room_type = st.selectbox("Room Type", ["Chambre", "Salon", "Couloir", "Salle de Bain"])
            source_type = st.selectbox("Source Type", ["LOCAL", "RTSP", "USB"])
            cam_status = st.selectbox("Status", ["ACTIVE", "STANDBY", "OFFLINE"])

            if st.form_submit_button("Save Camera", icon=":material/save:", type="primary", width="stretch"):
                if cam_id.strip() and cam_name.strip():
                    upsert_camera(cam_id.strip(), cam_name.strip(), cam_room, cam_status, source_type, room_type)
                    clear_data_cache()
                    st.success(f"Camera {cam_id} saved.")
                    st.rerun()
                else:
                    st.warning("Camera ID and Name are required.")
