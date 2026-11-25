"""
Dashboard Overview — Main operational summary for FallCare Admin.
"""

from datetime import datetime
import pandas as pd
import streamlit as st

from backend.database import read_live_state
from ui_helpers import (
    filter_df_by_date,
    format_status,
    incidents_to_dataframe,
    load_cameras,
    load_counts,
    load_incidents,
    load_residents,
)

# ---------- Real Data Loading ----------
counts = load_counts()
residents = load_residents()
cameras = load_cameras()
incidents = load_incidents(limit=300)
live_state = read_live_state()

active_cams = sum(1 for c in cameras if str(c.get("status", "")).upper() == "ACTIVE")
offline_cams = sum(1 for c in cameras if str(c.get("status", "")).upper() == "OFFLINE")
if live_state and live_state.get("is_live") and active_cams == 0:
    active_cams = 1

# Urgent banner only if pending critical/high incidents exist
if counts["pending"] > 0:
    with st.container(border=True):
        b_col1, b_col2 = st.columns([9, 3], vertical_alignment="center")
        with b_col1:
            st.error(
                f"{counts['pending']} incident(s) awaiting caregiver verification.",
                icon=":material/emergency:",
            )
        with b_col2:
            if st.button("Review Pending", icon=":material/arrow_forward:", type="primary", width="stretch"):
                st.session_state["nav_target"] = "Incidents"
                st.switch_page("app_pages/incidents.py")

# ---------- Compact KPI Row ----------
st.subheader("Facility Overview", anchor=False)
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    st.metric("Residents", len(residents), border=True)
with k2:
    st.metric("Cameras Online", active_cams, delta=f"{offline_cams} offline" if offline_cams else "All ready",
              delta_color="inverse" if offline_cams else "normal", border=True)
with k3:
    st.metric("Falls Today", counts["today"], border=True)
with k4:
    st.metric("Pending Review", counts["pending"],
              delta="Action needed" if counts["pending"] > 0 else "Clear",
              delta_color="inverse" if counts["pending"] > 0 else "off", border=True)
with k5:
    st.metric("Confirmed", counts["confirmed"], border=True)
with k6:
    st.metric("Resolved", counts["resolved"], border=True)

# ---------- Incident Activity Overview ----------
st.subheader("Incident Activity", anchor=False)

f_col1, f_col2 = st.columns([5, 5], vertical_alignment="bottom")
with f_col1:
    date_range = st.segmented_control(
        "Timeframe",
        ["Today", "Last 7 Days", "Last 30 Days", "All Time", "Custom Range"],
        default="Last 30 Days",
        key="dash_date_range",
    )
custom_start = custom_end = None
if date_range == "Custom Range":
    with f_col2:
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            custom_start = st.date_input("From", value=datetime.now().date(), key="dash_start")
        with c_d2:
            custom_end = st.date_input("To", value=datetime.now().date(), key="dash_end")

df_all = incidents_to_dataframe(incidents)
df_filtered = filter_df_by_date(df_all, date_range or "All Time", custom_start, custom_end)

if df_filtered.empty:
    with st.container(border=True):
        st.info("No incident activity recorded for the selected timeframe.", icon=":material/info:")
else:
    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            st.markdown("**Falls Detected Over Time (Confirmed vs False Alerts)**")
            daily = (
                df_filtered.assign(
                    Status=df_filtered["status"].map(format_status)
                )
                .groupby(["date", "Status"])
                .size()
                .unstack(fill_value=0)
            )
            st.bar_chart(daily, alt="Falls detected per day by verification status")

    with ch2:
        with st.container(border=True):
            st.markdown("**Distribution by Room & Severity**")
            tab_room, tab_sev = st.segmented_control(
                "Breakdown",
                ["By Room", "By Severity"],
                default="By Room",
                label_visibility="collapsed",
                key="dash_breakdown",
            ), None
            if tab_room == "By Room":
                room_df = df_filtered["room"].fillna("Unknown").value_counts().rename_axis("Room").reset_index(name="Incidents")
                st.bar_chart(room_df, x="Room", y="Incidents", color="#2563EB", alt="Incidents by room")
            else:
                sev_df = (
                    df_filtered["risk_level"]
                    .fillna("MEDIUM")
                    .str.upper()
                    .value_counts()
                    .rename_axis("Severity")
                    .reset_index(name="Incidents")
                )
                st.bar_chart(sev_df, x="Severity", y="Incidents", color="#DC2626", alt="Incidents by severity")

# ---------- Recent Incidents Table ----------
st.subheader("Recent Incidents", anchor=False)

if not incidents:
    with st.container(border=True):
        st.info("No incidents have been recorded yet. Start monitoring from Live Monitoring or the Camera App.", icon=":material/check_circle:")
else:
    # Prioritize pending critical/high incidents at the top
    severity_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    status_rank = {"EN_ATTENTE": 0, "CONFIRME": 1, "FAUSSE_ALERTE": 2, "RESOLU": 3}

    sorted_incidents = sorted(
        incidents,
        key=lambda x: (
            status_rank.get(x.get("status", "EN_ATTENTE"), 9),
            severity_rank.get(str(x.get("risk_level", "MEDIUM")).upper(), 9),
            -(x.get("id", 0)),
        ),
    )[:15]

    table_rows = []
    for inc in sorted_incidents:
        table_rows.append({
            "DB_ID": inc["id"],
            "Incident ID": inc["event_id"],
            "Resident": inc.get("resident_name") or "Unassigned",
            "Room": inc.get("room") or "—",
            "Detection Time": inc.get("timestamp_wall") or "—",
            "Severity": str(inc.get("risk_level") or "MEDIUM").upper(),
            "Score": round(float(inc.get("fall_score") or 0.0), 2),
            "Status": format_status(inc.get("status", "EN_ATTENTE")),
        })

    table_df = pd.DataFrame(table_rows)

    with st.container(border=True):
        st.caption("Select a row to open full incident details and verification actions.")
        selection = st.dataframe(
            table_df.drop(columns=["DB_ID"]),
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Score": st.column_config.ProgressColumn(
                    "Detection Score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
            alt="Recent fall incidents prioritized by pending and severity",
        )

        selected_rows = selection.selection.rows if selection and selection.selection else []
        if selected_rows:
            chosen_idx = selected_rows[0]
            chosen_db_id = int(table_df.iloc[chosen_idx]["DB_ID"])
            chosen_event_id = table_df.iloc[chosen_idx]["Incident ID"]
            act1, act2 = st.columns([8, 4], vertical_alignment="center")
            with act1:
                st.markdown(f"Selected: **`{chosen_event_id}`** ({table_df.iloc[chosen_idx]['Room']})")
            with act2:
                if st.button("Open Incident Details", icon=":material/open_in_new:", type="primary", width="stretch"):
                    st.session_state["selected_incident_id"] = chosen_db_id
                    st.switch_page("app_pages/incidents.py")
