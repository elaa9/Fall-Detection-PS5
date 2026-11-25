"""
Notifications Center — Real-time fall alerts, pending reminders, and system warnings.
"""

import streamlit as st

from backend.database import mark_all_notifications_read, mark_notification_read
from ui_helpers import (
    clear_data_cache,
    load_cameras,
    load_counts,
    load_notifications,
    load_unread_count,
)

unread = load_unread_count()
counts = load_counts()
cameras = load_cameras()

h1, h2, h3 = st.columns([6, 3, 3], vertical_alignment="bottom")
with h1:
    cat_filter = st.segmented_control(
        "Filter",
        ["All", "Unread", "Fall Alerts", "Confirmed", "System Warnings"],
        default="All",
        key="notif_filter",
    )
with h2:
    st.metric("Unread Notifications", unread, border=True)
with h3:
    if st.button("Mark All as Read", icon=":material/done_all:", type="primary", width="stretch", disabled=unread == 0):
        mark_all_notifications_read()
        clear_data_cache()
        st.rerun()

# System & Camera Warnings derived from real DB state
offline_cams = [c for c in cameras if str(c.get("status", "")).upper() == "OFFLINE"]
if cat_filter in ("All", "System Warnings") and (offline_cams or counts["pending"] > 0):
    with st.container(border=True):
        st.markdown("**System & Camera Warnings**")
        if counts["pending"] > 0:
            st.warning(f"{counts['pending']} incident(s) still awaiting caregiver verification.", icon=":material/pending_actions:")
        for cam in offline_cams:
            st.warning(f"Camera `{cam['id']}` ({cam['room']}) is currently offline.", icon=":material/videocam_off:")

notifs = load_notifications(unread_only=(cat_filter == "Unread"), limit=100)
if cat_filter == "Fall Alerts":
    notifs = [n for n in notifs if n.get("category") == "FALL_ALERT"]
elif cat_filter == "Confirmed":
    notifs = [n for n in notifs if n.get("category") == "CONFIRMED"]
elif cat_filter == "System Warnings":
    notifs = [n for n in notifs if n.get("category") == "SYSTEM"]

st.subheader(f"Notification Feed ({len(notifs)})", anchor=False)

if not notifs:
    with st.container(border=True):
        st.info("No notifications to display.", icon=":material/notifications_off:")
else:
    for n in notifs:
        is_unread = not bool(n.get("is_read"))
        sev = str(n.get("severity") or "INFO").upper()
        badge = ":red-badge[Unread]" if is_unread else ":gray-badge[Read]"
        sev_badge = ":red-badge[CRITICAL]" if sev == "CRITICAL" else (":orange-badge[HIGH]" if sev == "HIGH" else ":blue-badge[INFO]")

        with st.container(border=True):
            c1, c2 = st.columns([9, 3], vertical_alignment="center")
            with c1:
                st.markdown(f"**{n['title']}**  {badge} {sev_badge}")
                st.caption(f"{n['message']} · `{n['created_at']}`")
            with c2:
                if is_unread:
                    if st.button("Mark Read", icon=":material/check:", key=f"read_n_{n['id']}", width="stretch"):
                        mark_notification_read(n["id"])
                        clear_data_cache()
                        st.rerun()
