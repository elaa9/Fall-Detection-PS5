"""
Email Configuration — SMTP gateway (.env), caregiver recipients, and test dispatch.
"""

import os
import streamlit as st

from backend.database import EVIDENCE_DIR
from backend.notifications import notification_service

st.subheader("SMTP Gateway Status", anchor=False)
with st.container(border=True):
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown("**SMTP Server**")
        st.code(f"{notification_service.smtp_host}:{notification_service.smtp_port}")
    with e2:
        st.markdown("**Sender Email**")
        st.code(notification_service.smtp_user)
    with e3:
        st.markdown("**Primary Recipient**")
        st.code(notification_service.recipient_email)
    with e4:
        st.markdown("**Credentials**")
        if notification_service.smtp_password:
            st.markdown(":green-badge[:material/check_circle: Configured]")
        else:
            st.markdown(":orange-badge[:material/warning: Missing App Password]")

col_form, col_test = st.columns([7, 5])

with col_form:
    with st.container(border=True):
        st.subheader("SMTP & Recipient Settings (.env)", anchor=False)
        with st.form("smtp_settings_form"):
            s_host = st.text_input("SMTP Host", value=notification_service.smtp_host)
            s_port = st.number_input("SMTP Port", value=int(notification_service.smtp_port))
            s_user = st.text_input("Sender Email", value=notification_service.smtp_user)
            s_pass = st.text_input(
                "Google App Password",
                type="password",
                value=notification_service.smtp_password,
                help="Stored locally in .env",
            )
            s_dest = st.text_input("Caregiver / Emergency Recipient Email", value=notification_service.recipient_email)

            st.markdown("**Notification Preferences**")
            p1, p2 = st.columns(2)
            with p1:
                st.checkbox("Send email on critical/high falls", value=True, key="pref_crit")
            with p2:
                st.checkbox("Attach camera evidence snapshot", value=True, key="pref_snap")

            if st.form_submit_button("Save Configuration", icon=":material/save:", type="primary", width="stretch"):
                if notification_service.save_to_env(s_host, int(s_port), s_user, s_pass, s_dest):
                    st.success("SMTP configuration saved to `.env`.")
                    st.rerun()
                else:
                    st.error("Failed to update `.env`.")

with col_test:
    with st.container(border=True):
        st.subheader("Test Alert Dispatch", anchor=False)
        st.caption(f"Sends a test fall alert email to `{notification_service.recipient_email}`.")

        if st.button("Send Test Email", icon=":material/send:", type="primary", width="stretch"):
            with st.spinner("Dispatching test email..."):
                sample_snap = None
                if os.path.exists(EVIDENCE_DIR):
                    for fname in os.listdir(EVIDENCE_DIR):
                        if fname.lower().endswith((".jpg", ".png")) and fname != "live_feed.jpg":
                            sample_snap = os.path.join(EVIDENCE_DIR, fname)
                            break
                ok = notification_service.notify_fall_incident(
                    event_id="TEST-ALERT-001",
                    room="Chambre 102",
                    resident_name="Mme. Jeanne Dupont",
                    fall_score=0.96,
                    risk_level="CRITICAL",
                    qwen_reasoning="Test alert triggered from FallCare Admin Dashboard.",
                    recommended_action="Immediate caregiver verification in Chambre 102.",
                    snapshot_path=sample_snap,
                )
                if ok and notification_service.smtp_password:
                    st.success(f"Test email sent to {notification_service.recipient_email}.")
                elif not notification_service.smtp_password:
                    st.warning("Logged locally. Add an App Password to send via SMTP.")
                else:
                    st.error("SMTP dispatch failed. Verify credentials and network.")

    with st.container(border=True):
        st.subheader("Local Dispatch Log", anchor=False)
        log_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "notifications.log")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            st.text_area("Recent entries", value="".join(lines[-15:]), height=180, label_visibility="collapsed")
        else:
            st.caption("No local dispatch logs recorded yet.")
