"""
Statistics & Reports — Epidemiological trends, verification metrics, and exports.
"""

from datetime import datetime
import pandas as pd
import streamlit as st

from ui_helpers import (
    filter_df_by_date,
    format_status,
    incidents_to_dataframe,
    load_incidents,
)

incidents = load_incidents(limit=500)
df_all = incidents_to_dataframe(incidents)

f1, f2 = st.columns([6, 6], vertical_alignment="bottom")
with f1:
    date_range = st.segmented_control(
        "Reporting Period",
        ["Today", "Last 7 Days", "Last 30 Days", "All Time", "Custom Range"],
        default="All Time",
        key="stat_date_range",
    )
custom_start = custom_end = None
if date_range == "Custom Range":
    with f2:
        c1, c2 = st.columns(2)
        with c1:
            custom_start = st.date_input("Start Date", value=datetime.now().date(), key="stat_start")
        with c2:
            custom_end = st.date_input("End Date", value=datetime.now().date(), key="stat_end")

df = filter_df_by_date(df_all, date_range or "All Time", custom_start, custom_end)

if df.empty:
    with st.container(border=True):
        st.info("No incident data available for the selected reporting period.", icon=":material/analytics:")
else:
    total = len(df)
    confirmed = int((df["status"] == "CONFIRME").sum())
    false_alarms = int((df["status"] == "FAUSSE_ALERTE").sum())
    resolved = int((df["status"] == "RESOLU").sum())

    # Calculate real average verification time where verified_at is recorded
    avg_verif_str = "—"
    if "verified_at" in df.columns and "dt" in df.columns:
        ver_dt = pd.to_datetime(df["verified_at"], errors="coerce")
        diffs = (ver_dt - df["dt"]).dt.total_seconds().dropna()
        diffs = diffs[diffs >= 0]
        if not diffs.empty:
            avg_sec = float(diffs.mean())
            avg_verif_str = f"{avg_sec / 60:.1f} min" if avg_sec >= 60 else f"{avg_sec:.0f} sec"

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Total Incidents", total, border=True)
    with k2:
        st.metric("Confirmed Falls", confirmed, f"{confirmed / max(total, 1) * 100:.1f}%", border=True)
    with k3:
        st.metric("False Alarms", false_alarms, f"{false_alarms / max(total, 1) * 100:.1f}%", border=True)
    with k4:
        st.metric("Resolved", resolved, border=True)
    with k5:
        st.metric("Avg. Verification Time", avg_verif_str, border=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Incidents Over Time**")
            over_time = df.groupby("date").size().rename_axis("Date").reset_index(name="Incidents")
            st.line_chart(over_time, x="Date", y="Incidents", color="#2563EB", alt="Incidents over time")

    with c2:
        with st.container(border=True):
            st.markdown("**Confirmed Falls vs False Alarms**")
            comp = df["status"].map(format_status).value_counts().rename_axis("Status").reset_index(name="Count")
            st.bar_chart(comp, x="Status", y="Count", color="#16A34A", alt="Verification breakdown")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            st.markdown("**Incidents by Room**")
            by_room = df["room"].fillna("Unknown").value_counts().rename_axis("Room").reset_index(name="Incidents")
            st.bar_chart(by_room, x="Room", y="Incidents", color="#D97706", alt="Incidents by room")

    with c4:
        with st.container(border=True):
            st.markdown("**Incidents by Resident**")
            by_res = df["resident_name"].fillna("Unassigned").value_counts().rename_axis("Resident").reset_index(name="Incidents")
            st.bar_chart(by_res, x="Resident", y="Incidents", color="#2563EB", alt="Incidents by resident")

    # Weekly / Monthly Summary
    with st.container(border=True):
        st.markdown("**Periodic Summary (Weekly / Monthly)**")
        agg_mode = st.segmented_control("Granularity", ["Weekly", "Monthly"], default="Weekly", label_visibility="collapsed")
        df_sum = df.dropna(subset=["dt"]).copy()
        if not df_sum.empty:
            freq = "W" if agg_mode == "Weekly" else "ME"
            df_sum["Period"] = df_sum["dt"].dt.to_period(freq).astype(str)
            summary_tbl = (
                df_sum.groupby("Period")
                .agg(
                    Total=("id", "count"),
                    Confirmed=("status", lambda s: int((s == "CONFIRME").sum())),
                    False_Alarms=("status", lambda s: int((s == "FAUSSE_ALERTE").sum())),
                    Resolved=("status", lambda s: int((s == "RESOLU").sum())),
                    Avg_Score=("fall_score", "mean"),
                )
                .reset_index()
            )
            summary_tbl["Avg_Score"] = summary_tbl["Avg_Score"].round(2)
            st.dataframe(summary_tbl, width="stretch", hide_index=True, alt="Periodic incident summary")

    # Full Data Table & Export
    with st.container(border=True):
        st.markdown("**Detailed Incident Log & Export**")
        cols = [c for c in ["id", "event_id", "timestamp_wall", "room", "resident_name",
                             "fall_score", "risk_level", "status", "admin_notes"] if c in df.columns]
        st.dataframe(df[cols], width="stretch", hide_index=True, alt="Full incident log")

        e1, e2 = st.columns(2)
        with e1:
            st.download_button(
                "Export CSV Report",
                data=df[cols].to_csv(index=False).encode("utf-8"),
                file_name=f"fallcare_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:",
                width="stretch",
            )
        with e2:
            st.download_button(
                "Export JSON Report",
                data=df[cols].to_json(orient="records", indent=2).encode("utf-8"),
                file_name=f"fallcare_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                icon=":material/code:",
                width="stretch",
            )
