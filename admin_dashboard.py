"""
FallCare — Elderly Care Monitoring & Incident Management Platform (Port 8502)
"""

import streamlit as st

from backend.database import init_db, read_live_state
from ui_helpers import clear_data_cache, load_counts, load_unread_count

st.set_page_config(
    page_title="FallCare — Elderly Care Monitoring",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

# ---------- Session State Initialization ----------
if "admin_name" not in st.session_state:
    st.session_state["admin_name"] = "Dr. Nadia Mansouri"
if "admin_role" not in st.session_state:
    st.session_state["admin_role"] = "Facility Administrator"
if "admin_email" not in st.session_state:
    st.session_state["admin_email"] = "hmidaelaa9@gmail.com"

# ---------- Navigation Definition ----------
pages = {
    "Operations": [
        st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
        st.Page("app_pages/live_monitoring.py", title="Live Monitoring", icon=":material/videocam:"),
        st.Page("app_pages/incidents.py", title="Incidents", icon=":material/warning:"),
    ],
    "Facility Management": [
        st.Page("app_pages/residents.py", title="Residents", icon=":material/group:"),
        st.Page("app_pages/rooms_cameras.py", title="Rooms & Cameras", icon=":material/meeting_room:"),
        st.Page("app_pages/statistics.py", title="Statistics & Reports", icon=":material/analytics:"),
    ],
    "System": [
        st.Page("app_pages/notifications_page.py", title="Notifications", icon=":material/notifications:"),
        st.Page("app_pages/email_config.py", title="Email Configuration", icon=":material/mail:"),
        st.Page("app_pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
}

# Sidebar Brand Header
with st.sidebar:
    st.markdown("### :material/health_and_safety: FallCare")
    st.caption("Elderly Care Monitoring Platform")
    st.divider()

page = st.navigation(pages)

# Sidebar Footer — User Profile & Quick Refresh
with st.sidebar:
    st.divider()
    st.markdown(f"**{st.session_state['admin_name']}**")
    st.caption(st.session_state["admin_role"])
    if st.button("Refresh Data", icon=":material/refresh:", width="stretch"):
        clear_data_cache()
        st.rerun()

# ---------- Top Navigation Bar ----------
counts = load_counts()
unread = load_unread_count()
live = read_live_state()

top_title, top_search, top_status, top_bell, top_cfg = st.columns([4, 3, 2, 2, 1], vertical_alignment="center")

with top_title:
    st.caption(f"FallCare  /  {page.title}")
    st.title(page.title, anchor=False)

with top_search:
    q = st.text_input(
        "Global search",
        placeholder="Search incident ID or resident...",
        label_visibility="collapsed",
        key="topbar_search",
    )
    if q and page.title != "Incidents":
        st.session_state["global_search_apply"] = q
        st.session_state["topbar_search"] = ""
        st.switch_page("app_pages/incidents.py")

with top_status:
    if live and live.get("is_live") and live.get("any_fall"):
        st.markdown(":red-badge[:material/emergency: Alert Active]")
    elif counts["pending"] > 0:
        st.markdown(f":orange-badge[:material/warning: {counts['pending']} Pending]")
    elif live and live.get("is_live"):
        st.markdown(":green-badge[:material/check_circle: Monitoring Live]")
    else:
        st.markdown(":green-badge[:material/check_circle: Operational]")

with top_bell:
    bell_label = f"{unread} Unread" if unread > 0 else "Alerts"
    if st.button(bell_label, icon=":material/notifications:", width="stretch", key="topbar_bell"):
        st.switch_page("app_pages/notifications_page.py")

with top_cfg:
    if st.button("", icon=":material/settings:", help="Settings", width="stretch", key="topbar_settings"):
        st.switch_page("app_pages/settings.py")

st.divider()

# ---------- Render Active Page ----------
page.run()
