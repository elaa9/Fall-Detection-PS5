"""
Residents — Elderly resident directory, profile inspection, and management.
"""

import pandas as pd
import streamlit as st

from backend.database import add_resident, get_incidents_by_resident, update_resident
from ui_helpers import clear_data_cache, format_status, load_residents

residents = load_residents()

top_l, top_r = st.columns([8, 4], vertical_alignment="bottom")
with top_l:
    search_q = st.text_input(
        "Search residents",
        placeholder="Filter by name, room, caregiver, or ID...",
        key="res_search",
    )
with top_r:
    view_mode = st.segmented_control(
        "Action",
        ["Directory", "Add Resident"],
        default="Directory",
        label_visibility="collapsed",
        key="res_mode",
    )

if view_mode == "Add Resident":
    with st.container(border=True):
        st.subheader("Register New Resident", anchor=False)
        with st.form("add_resident_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                r_name = st.text_input("Full Name *", placeholder="e.g. Mme. Claire Moreau")
                r_age = st.number_input("Age", min_value=50, max_value=120, value=82)
            with c2:
                r_room = st.text_input("Assigned Room *", placeholder="e.g. Chambre 108")
                r_caregiver = st.text_input("Assigned Caregiver", value="Équipe Soignante")
            with c3:
                r_contact = st.text_input("Emergency Contact", placeholder="e.g. Fils: Paul Moreau")
                r_phone = st.text_input("Emergency Phone", placeholder="e.g. 06 11 22 33 44")

            r_status = st.selectbox("Current Status", ["ACTIVE", "UNDER_OBSERVATION", "DISCHARGED"])
            r_notes = st.text_area("Medical Notes & Fall Risk Factors", placeholder="Mobility notes, medications, assistive devices...")

            if st.form_submit_button("Save Resident", icon=":material/person_add:", type="primary"):
                if r_name.strip() and r_room.strip():
                    try:
                        add_resident(
                            name=r_name.strip(),
                            age=int(r_age),
                            room=r_room.strip(),
                            emergency_contact=r_contact.strip(),
                            phone=r_phone.strip(),
                            medical_notes=r_notes.strip(),
                            caregiver=r_caregiver.strip(),
                            status=r_status,
                        )
                        clear_data_cache()
                        st.success(f"Resident {r_name} registered.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not register resident: {exc}")
                else:
                    st.warning("Full name and assigned room are required.")
else:
    filtered = residents
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = [
            r for r in residents
            if q in r["name"].lower()
            or q in r["room"].lower()
            or q in str(r.get("caregiver") or "").lower()
            or q in f"res-{r['id']:03d}".lower()
        ]

    if not filtered:
        with st.container(border=True):
            st.info("No residents match your search or none are registered.", icon=":material/group_off:")
    else:
        col_tbl, col_prof = st.columns([7, 5])

        with col_tbl:
            st.subheader(f"Residents ({len(filtered)})", anchor=False)
            df_res = pd.DataFrame([
                {
                    "_id": r["id"],
                    "Resident ID": f"RES-{r['id']:03d}",
                    "Name": r["name"],
                    "Room": r["room"],
                    "Caregiver": r.get("caregiver") or "Équipe Soignante",
                    "Emergency Contact": r.get("emergency_contact") or "—",
                    "Incidents": int(r.get("incident_count") or 0),
                    "Status": r.get("status") or "ACTIVE",
                }
                for r in filtered
            ])
            sel = st.dataframe(
                df_res.drop(columns=["_id"]),
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                alt="Registered elderly care residents",
            )
            sel_rows = sel.selection.rows if sel and sel.selection else []
            if sel_rows:
                st.session_state["selected_resident_id"] = int(df_res.iloc[sel_rows[0]]["_id"])

            valid_ids = [r["id"] for r in filtered]
            if st.session_state.get("selected_resident_id") not in valid_ids:
                st.session_state["selected_resident_id"] = valid_ids[0]

        with col_prof:
            sel_id = st.session_state.get("selected_resident_id")
            res = next((r for r in filtered if r["id"] == sel_id), filtered[0])
            res_incidents = get_incidents_by_resident(res["id"])

            with st.container(border=True):
                st.markdown(f"### {res['name']}")
                st.caption(f"ID: `RES-{res['id']:03d}` · {res['room']} · Age {res.get('age') or '—'}")
                st.markdown(f"**Status:** `{res.get('status') or 'ACTIVE'}` · **Caregiver:** {res.get('caregiver') or 'Équipe Soignante'}")
                st.markdown(f"**Emergency Contact:** {res.get('emergency_contact') or '—'} (`{res.get('contact_phone') or '—'}`)")
                st.markdown(f"**Medical Notes:** {res.get('medical_notes') or 'None recorded.'}")

                st.divider()
                st.markdown(f"**Recorded Incidents ({len(res_incidents)})**")
                if not res_incidents:
                    st.caption("No incidents recorded for this resident.")
                else:
                    for inc in res_incidents[:5]:
                        st.caption(
                            f"`{inc['timestamp_wall']}` · **{inc['event_id']}** · "
                            f"{format_status(inc['status'])} (Score: {float(inc.get('fall_score') or 0):.2f})"
                        )

                st.divider()
                with st.expander("Edit Resident Profile"):
                    with st.form(f"edit_res_{res['id']}"):
                        e_name = st.text_input("Name", value=res["name"])
                        e_age = st.number_input("Age", min_value=50, max_value=120, value=int(res.get("age") or 80))
                        e_room = st.text_input("Room", value=res["room"])
                        e_caregiver = st.text_input("Caregiver", value=res.get("caregiver") or "Équipe Soignante")
                        e_contact = st.text_input("Emergency Contact", value=res.get("emergency_contact") or "")
                        e_phone = st.text_input("Phone", value=res.get("contact_phone") or "")
                        status_opts = ["ACTIVE", "UNDER_OBSERVATION", "DISCHARGED"]
                        curr_st = res.get("status") if res.get("status") in status_opts else "ACTIVE"
                        e_status = st.selectbox("Status", status_opts, index=status_opts.index(curr_st))
                        e_notes = st.text_area("Medical Notes", value=res.get("medical_notes") or "")

                        if st.form_submit_button("Update Profile", type="primary", width="stretch"):
                            update_resident(res["id"], e_name, int(e_age), e_room, e_contact, e_phone, e_notes, e_caregiver, e_status)
                            clear_data_cache()
                            st.success("Profile updated.")
                            st.rerun()
