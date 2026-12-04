"""
Incidents — Full incident triage, filtering, inspection, and resolution workflow.
"""

from datetime import datetime
import json
import os
import pandas as pd
import streamlit as st

from backend.database import (
    delete_all_incidents,
    delete_incident,
    get_incident_by_id,
    get_notifications,
    update_incident_status,
)
from ui_helpers import (
    clear_data_cache,
    filter_df_by_date,
    format_status,
    incidents_to_dataframe,
    load_incidents,
    load_residents,
    severity_badge,
    status_badge,
)

incidents = load_incidents(limit=300)
residents = load_residents()

# ---------- Filter & Search Bar ----------
with st.container(border=True):
    f1, f2, f3, f4, f5 = st.columns([3, 2, 2, 2, 2], vertical_alignment="bottom")
    with f1:
        default_q = st.session_state.pop("global_search_apply", "") or st.session_state.get("inc_search", "")
        search_q = st.text_input(
            "Search Incident ID or Resident",
            value=default_q,
            placeholder="e.g. EVT- or Dupont",
            key="inc_search",
        )
    with f2:
        status_opts = ["ALL", "EN_ATTENTE", "CONFIRME", "FAUSSE_ALERTE", "RESOLU"]
        status_labels = {"ALL": "All Statuses", "EN_ATTENTE": "Pending", "CONFIRME": "Confirmed",
                         "FAUSSE_ALERTE": "False Alarm", "RESOLU": "Resolved"}
        sel_status = st.selectbox("Status", status_opts, format_func=lambda x: status_labels[x], key="inc_status")
    with f3:
        sev_opts = ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"]
        sel_sev = st.selectbox("Severity", sev_opts, key="inc_sev")
    with f4:
        room_opts = ["All Rooms"] + sorted({r["room"] for r in residents} | {i.get("room") for i in incidents if i.get("room")})
        sel_room = st.selectbox("Room", room_opts, key="inc_room")
    with f5:
        sort_by = st.selectbox("Sort By", ["Newest First", "Oldest First", "Highest Severity"], key="inc_sort")

    date_filter = st.segmented_control(
        "Date Filter",
        ["All Time", "Today", "Last 7 Days", "Last 30 Days"],
        default="All Time",
        key="inc_date_filter",
    )

# Apply filters
df = incidents_to_dataframe(incidents)
if not df.empty:
    df = filter_df_by_date(df, date_filter or "All Time")
    if sel_status != "ALL":
        df = df[df["status"] == sel_status]
    if sel_sev != "ALL":
        df = df[df["risk_level"].fillna("MEDIUM").str.upper() == sel_sev]
    if sel_room != "All Rooms":
        df = df[df["room"] == sel_room]
    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            df["event_id"].fillna("").str.lower().str.contains(q, regex=False)
            | df["resident_name"].fillna("").str.lower().str.contains(q, regex=False)
            | df["room"].fillna("").str.lower().str.contains(q, regex=False)
        )
        df = df[mask]

    if sort_by == "Oldest First":
        df = df.sort_values("id", ascending=True)
    elif sort_by == "Highest Severity":
        sev_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        df = df.assign(_sev=df["risk_level"].fillna("MEDIUM").str.upper().map(sev_order).fillna(9))
        df = df.sort_values(["_sev", "id"], ascending=[True, False]).drop(columns=["_sev"])
    else:
        df = df.sort_values("id", ascending=False)

# ---------- Master / Detail Layout ----------
if df.empty:
    with st.container(border=True):
        st.info("No incidents match the current filters.", icon=":material/search_off:")
else:
    col_list, col_detail = st.columns([5, 7])

    with col_list:
        hdr_l, hdr_r = st.columns([7, 5], vertical_alignment="center")
        with hdr_l:
            st.subheader(f"Incidents ({len(df)})", anchor=False)
        with hdr_r:
            with st.popover("Clear All", icon=":material/delete_sweep:", width="stretch"):
                st.warning("Delete all recorded incidents and their snapshots?")
                if st.button("Confirm Clear All", type="primary", width="stretch", key="btn_clear_all_inc"):
                    delete_all_incidents()
                    st.session_state.pop("selected_incident_id", None)
                    clear_data_cache()
                    st.rerun()
        display_df = pd.DataFrame({
            "ID": df["id"],
            "Event": df["event_id"],
            "Resident": df["resident_name"].fillna("Unassigned"),
            "Room": df["room"].fillna("—"),
            "Severity": df["risk_level"].fillna("MEDIUM").str.upper(),
            "Status": df["status"].map(format_status),
        })

        selection = st.dataframe(
            display_df.drop(columns=["ID"]),
            width="stretch",
            hide_index=True,
            height=560,
            on_select="rerun",
            selection_mode="single-row",
            alt="Filtered list of fall incidents",
        )
        sel_rows = selection.selection.rows if selection and selection.selection else []
        if sel_rows:
            st.session_state["selected_incident_id"] = int(display_df.iloc[sel_rows[0]]["ID"])

        # Ensure selected_incident_id is valid
        valid_ids = [int(x) for x in df["id"].tolist()]
        if st.session_state.get("selected_incident_id") not in valid_ids:
            st.session_state["selected_incident_id"] = valid_ids[0]

    with col_detail:
        inc_id = st.session_state.get("selected_incident_id")
        inc = get_incident_by_id(inc_id) if inc_id else None

        if not inc:
            st.info("Select an incident from the list to view details.")
        else:
            with st.container(border=True):
                # Header
                h1, h2 = st.columns([8, 4], vertical_alignment="center")
                with h1:
                    st.markdown(f"### Incident #{inc['id']} · `{inc['event_id']}`")
                    st.markdown(f"{status_badge(inc['status'])}  {severity_badge(inc.get('risk_level', 'MEDIUM'))}")
                with h2:
                    st.metric("Detection Score", f"{float(inc.get('fall_score') or 0):.2f}", border=True)

                st.divider()

                # Incident & Resident Metadata
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown("**Incident Information**")
                    st.markdown(f"- **Detected:** {inc.get('timestamp_wall', '—')}")
                    st.markdown(f"- **Room:** {inc.get('room', '—')}")
                    st.markdown(f"- **Camera:** `{inc.get('camera_id', '—')}`")
                    st.markdown(f"- **Track ID:** `{inc.get('track_id', '—')}`")
                with m2:
                    st.markdown("**Resident Information**")
                    st.markdown(f"- **Name:** {inc.get('resident_name') or 'Unassigned'}")
                    st.markdown(f"- **Age:** {inc.get('resident_age') or '—'}")
                    st.markdown(f"- **Caregiver:** {inc.get('resident_caregiver') or '—'}")
                    st.markdown(f"- **Emergency Contact:** {inc.get('emergency_contact') or '—'} ({inc.get('contact_phone') or '—'})")

                st.divider()

                # Evidence Snapshot & Movement Telemetry
                ev_col1, ev_col2 = st.columns([6, 6])
                with ev_col1:
                    st.markdown("**Detection Evidence**")
                    snap = inc.get("snapshot_path")
                    if snap and os.path.exists(snap):
                        st.image(snap, width="stretch", alt=f"Evidence snapshot for {inc['event_id']}")
                    else:
                        st.caption("No snapshot image available for this incident.")
                with ev_col2:
                    st.markdown("**Movement & Kinematic Telemetry**")
                    st.markdown(f"- **YOLO Confidence:** `{float(inc.get('person_detection_conf') or 0):.2f}`")
                    st.markdown(f"- **Posture Transition:** `{inc.get('posture_transition') or '—'}`")
                    st.markdown(f"- **Ground Duration:** `{float(inc.get('ground_position_duration') or 0):.1f} s`")
                    if inc.get("torso_angle") is not None:
                        st.markdown(f"- **Torso Angle:** `{float(inc['torso_angle']):.1f}°`")
                    if inc.get("aspect_ratio") is not None:
                        st.markdown(f"- **Aspect Ratio:** `{float(inc['aspect_ratio']):.2f}`")

                # Ollama AI Explanation (when available)
                reasoning_txt = (inc.get("qwen_reasoning") or "").strip()
                if reasoning_txt:
                    st.divider()
                    st.markdown("**AI Incident Explanation (Ollama)**")
                    st.info(
                        f"{reasoning_txt}\n\n**Recommended Action:** {inc.get('recommended_action') or 'Verify resident status.'}",
                        icon=":material/psychology:",
                    )

                st.divider()

                # Administrator Actions
                st.markdown("**Verification & Resolution Actions**")
                notes_val = st.text_area(
                    "Administrator / Caregiver Comments",
                    value=inc.get("admin_notes") or "",
                    placeholder="Document caregiver response, resident condition, or verification outcome...",
                    key=f"inc_notes_{inc['id']}",
                )

                act1, act2, act3, act4, act5 = st.columns(5)
                with act1:
                    if st.button("Confirm Fall", icon=":material/emergency:", type="primary", width="stretch", key=f"btn_conf_{inc['id']}"):
                        update_incident_status(inc["id"], "CONFIRME", notes_val, actor=st.session_state.get("admin_name", "Administrator"))
                        clear_data_cache()
                        st.rerun()
                with act2:
                    if st.button("False Alarm", icon=":material/cancel:", width="stretch", key=f"btn_false_{inc['id']}"):
                        update_incident_status(inc["id"], "FAUSSE_ALERTE", notes_val, actor=st.session_state.get("admin_name", "Administrator"))
                        clear_data_cache()
                        st.rerun()
                with act3:
                    if st.button("Request Review", icon=":material/pending:", width="stretch", key=f"btn_req_{inc['id']}"):
                        update_incident_status(inc["id"], "EN_ATTENTE", notes_val, actor=st.session_state.get("admin_name", "Administrator"))
                        clear_data_cache()
                        st.rerun()
                with act4:
                    if st.button("Resolve", icon=":material/check_circle:", width="stretch", key=f"btn_res_{inc['id']}"):
                        update_incident_status(inc["id"], "RESOLU", notes_val, actor=st.session_state.get("admin_name", "Administrator"))
                        clear_data_cache()
                        st.rerun()
                with act5:
                    with st.popover("Delete", icon=":material/delete:", width="stretch"):
                        st.warning(f"Permanently delete Incident #{inc['id']} (`{inc['event_id']}`)?")
                        if st.button("Confirm Delete", type="primary", width="stretch", key=f"btn_del_{inc['id']}"):
                            delete_incident(inc["id"])
                            st.session_state.pop("selected_incident_id", None)
                            clear_data_cache()
                            st.rerun()

                st.divider()

                # Notification & Verification History
                h_col1, h_col2 = st.columns(2)
                with h_col1:
                    st.markdown("**Verification & Resolution History**")
                    history_raw = inc.get("history_json")
                    if history_raw:
                        try:
                            entries = json.loads(history_raw)
                            for entry in reversed(entries):
                                st.caption(f"`{entry.get('timestamp', '')}` · **{entry.get('action', '')}** ({entry.get('actor', '')}) {entry.get('details', '')}")
                        except Exception:
                            st.caption("History unavailable.")
                    else:
                        st.caption(f"Created at `{inc.get('timestamp_wall', '—')}`")
                        if inc.get("verified_at"):
                            st.caption(f"Verified at `{inc['verified_at']}`")
                        if inc.get("resolved_at"):
                            st.caption(f"Resolved at `{inc['resolved_at']}`")

                with h_col2:
                    st.markdown("**Notification History**")
                    notifs = [n for n in get_notifications(limit=100) if n.get("event_id") == inc["event_id"]]
                    if notifs:
                        for n in notifs:
                            st.caption(f"`{n['created_at']}` · {n['title']} ({'Read' if n['is_read'] else 'Unread'})")
                    else:
                        st.caption("No notification records linked to this event.")
