"""
Settings — Administrator profile, monitoring preferences, and system health.
"""

import streamlit as st

from backend.database import DB_PATH, EVIDENCE_DIR, read_live_state
from ui_helpers import clear_data_cache

live = read_live_state()

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("Administrator Profile", anchor=False)
        with st.form("admin_profile_form"):
            name = st.text_input("Full Name", value=st.session_state.get("admin_name", "Dr. Nadia Mansouri"))
            role = st.text_input("Role", value=st.session_state.get("admin_role", "Facility Administrator"))
            email = st.text_input("Work Email", value=st.session_state.get("admin_email", "hmidaelaa9@gmail.com"))
            if st.form_submit_button("Save Profile", icon=":material/save:", type="primary", width="stretch"):
                st.session_state["admin_name"] = name
                st.session_state["admin_role"] = role
                st.session_state["admin_email"] = email
                st.success("Administrator profile updated.")
                st.rerun()

with col2:
    with st.container(border=True):
        st.subheader("System & Storage Status", anchor=False)
        st.markdown(f"- **Database Path:** `{DB_PATH}`")
        st.markdown(f"- **Evidence Directory:** `{EVIDENCE_DIR}`")
        st.markdown(f"- **Camera App Endpoint:** `http://localhost:8501`")
        stream_txt = "Streaming" if (live and live.get("is_live")) else "Idle / Standby"
        st.markdown(f"- **Pipeline Status:** `{stream_txt}`")

        st.divider()
        if st.button("Clear UI Cache & Reload Data", icon=":material/refresh:", width="stretch"):
            clear_data_cache()
            st.success("Cache cleared.")
            st.rerun()
