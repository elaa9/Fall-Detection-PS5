"""
Fall Detection & Tracking — Admin Dashboard
============================================
Run:  streamlit run app.py
"""

import os
import tempfile

import cv2
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from fall_engine import process_video, SNAPSHOTS_DIR, MP_OK
import database as db

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fall Detection — Admin",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0f1b2d; }
[data-testid="stSidebar"] * { color: #cdd6f4 !important; }

.fall-banner {
    background: linear-gradient(90deg,#ff0000aa,#cc000055);
    border: 3px solid #ff4444; border-radius:10px;
    padding:16px 24px; text-align:center;
    font-size:1.4rem; font-weight:700; color:#fff;
    animation: pulse 1s infinite;
}
@keyframes pulse {
    0%  { box-shadow:0 0 0  0 #ff444488; }
    70% { box-shadow:0 0 0 12px #ff444400; }
    100%{ box-shadow:0 0 0  0 #ff444400; }
}
.kpi {
    background:#1e3a5f; border-radius:10px;
    padding:16px; text-align:center; color:#fff;
}
.kpi h2 { margin:0; font-size:2.2rem; }
.kpi p  { margin:2px 0 0; font-size:.85rem; opacity:.8; }
.inc-fall { background:#ff222222; border-left:4px solid #ff4444;
            padding:10px 14px; border-radius:6px; margin-bottom:8px; }
.inc-ok   { background:#22ff4422; border-left:4px solid #44ff66;
            padding:10px 14px; border-radius:6px; margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/80/fall-detector.png", width=70)
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    yolo_name = st.selectbox(
        "YOLO model",
        ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"],
    )
    use_pose = st.checkbox(
        "MediaPipe Pose (torso angle)",
        value=MP_OK, disabled=not MP_OK,
    )
    stride = st.slider("Process 1 frame out of N", 1, 6, 1,
                       help="1 = most accurate.")

    st.markdown("### 🎚 Detection thresholds")
    st.info("Lower values = more sensitive. Raise if too many false positives.")
    params = {
        "aspect_thr": st.slider("Aspect ratio (lying)", 0.5, 2.5, 1.0, 0.05,
                                 help="bbox width/height > this → lying"),
        "angle_thr":  st.slider("Torso angle (°)",      15,  85,  45,
                                 help="MediaPipe trunk angle from vertical"),
        "drop_thr":   st.slider("Centroid drop",        0.05, 0.9, 0.15, 0.05,
                                 help="How fast the centroid falls"),
        "confirm_s":  st.slider("Confirm after lying (s)", 0.2, 5.0, 0.5, 0.1,
                                 help="Seconds on ground before alert fires"),
    }
    cam_label = st.text_input("Camera / room label", "Chambre 1")
    st.markdown("---")

    # DB status badge
    stats = db.summary_stats()
    st.markdown(f"**🗄️ Database:** `fall_detection.db`")
    st.markdown(f"- **{stats['total']}** incidents stored")
    st.markdown(f"- **{stats['unacked']}** pending acknowledgement")
    st.caption("🛡️ Fall Detection System v3.0 · Elaa HMIDA · 2026")


# ══════════════════════════════════════════════════════════════════════════
#  Tabs
# ══════════════════════════════════════════════════════════════════════════
tab_live, tab_alerts, tab_stats, tab_db, tab_about = st.tabs([
    "📹 Live Detection",
    "🚨 Admin Alerts",
    "📊 Statistics",
    "🗄️ Database",
    "ℹ️ About",
])


# ══════════════════════════════════════════════════════════════════════════
#  TAB 1 — LIVE DETECTION
# ══════════════════════════════════════════════════════════════════════════
with tab_live:
    st.header("📹 Video Fall Detection")

    # ── Mode selector ─────────────────────────────────────────────────────
    mode = st.radio(
        "Input mode",
        ["📁 Upload multiple videos", "🎬 Use bundled sample"],
        horizontal=True,
    )

    # ── Build the queue of (video_path, label) to process ─────────────────
    video_queue = []   # list of {"path": str, "label": str, "name": str}

    sample_video = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "fall-01-cam0.mp4",
    )

    if mode == "🎬 Use bundled sample":
        if os.path.exists(sample_video):
            video_queue.append({
                "path" : sample_video,
                "label": cam_label,
                "name" : "fall-01-cam0.mp4",
            })
        else:
            st.warning("Sample video not found.")

    else:
        uploaded_files = st.file_uploader(
            "Upload one or more surveillance videos",
            type=["mp4", "avi", "mov", "mkv"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            st.markdown(f"**{len(uploaded_files)} video(s) queued**")

            # Allow assigning a camera label to each file
            with st.expander("🏷️ Assign camera labels (optional)", expanded=False):
                for i, f in enumerate(uploaded_files):
                    lbl = st.text_input(
                        f"Label for `{f.name}`",
                        value=f"Camera {i+1}",
                        key=f"lbl_{i}_{f.name}",
                    )
                    # save label back so we can use it below
                    f._label = lbl

            for f in uploaded_files:
                label = getattr(f, "_label", cam_label)
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp.write(f.read())
                tmp.close()
                video_queue.append({
                    "path" : tmp.name,
                    "label": label,
                    "name" : f.name,
                })

    # ── Show queue summary ────────────────────────────────────────────────
    if video_queue:
        st.markdown("---")
        st.markdown(f"### 📋 Queue — {len(video_queue)} video(s)")
        for i, v in enumerate(video_queue):
            st.markdown(f"  `{i+1}.` **{v['name']}** → 📍 _{v['label']}_")

        col_run, col_stop = st.columns(2)
        run_btn  = col_run.button("▶️  Start Analysis", type="primary")
        stop_btn = col_stop.button("⏹  Stop")

        if "stop_flag" not in st.session_state:
            st.session_state.stop_flag = False
        if stop_btn:
            st.session_state.stop_flag = True
        if run_btn:
            st.session_state.stop_flag = False

        if run_btn:
            total_falls   = 0
            all_run_falls = []

            # ── Per-video header ──────────────────────────────────────────
            overall_bar = st.progress(0.0, text="Starting …")

            for vid_idx, video_item in enumerate(video_queue):
                if st.session_state.stop_flag:
                    st.warning("⏹ Stopped by user.")
                    break

                vname  = video_item["name"]
                vpath  = video_item["path"]
                vlabel = video_item["label"]

                st.markdown(f"#### Processing `{vname}` — 📍 {vlabel}")
                overall_bar.progress(
                    vid_idx / len(video_queue),
                    text=f"Video {vid_idx+1}/{len(video_queue)}: {vname}",
                )

                prog_bar    = st.progress(0.0)
                col_vid, col_side = st.columns([3, 1])
                frame_slot  = col_vid.empty()
                status_slot = col_side.empty()
                col_side.markdown("**Event log**")
                log_slot    = col_side.empty()

                this_video_falls = []

                def on_frame_cb(rgb, stats,
                                _pb=prog_bar, _fs=frame_slot,
                                _ss=status_slot, _ls=log_slot,
                                _falls=this_video_falls):
                    _fs.image(rgb, channels="RGB", use_container_width=True)
                    _pb.progress(
                        stats["progress"],
                        text=f"t={stats['t']:.1f}s | {stats['n_persons']} person(s)",
                    )
                    if stats["any_fall"]:
                        _ss.markdown(
                            '<div class="fall-banner">🚨 FALL DETECTED!</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        _ss.success("✅ No fall")
                    _ls.markdown(
                        "\n\n".join(
                            f"🚨 `{e['timestamp']}` — {e['source']}"
                            for e in _falls
                        ) or "_No events yet_"
                    )

                def on_fall_cb(inc,
                               _falls=this_video_falls,
                               _all=all_run_falls):
                    _falls.append(inc)
                    _all.append(inc)
                    st.toast(
                        f"🚨 FALL — {inc['source']} at t={inc['time_in_video']}s",
                        icon="🚨",
                    )

                incidents = process_video(
                    video_path   = vpath,
                    params       = params,
                    yolo_name    = yolo_name,
                    use_pose     = use_pose,
                    stride       = stride,
                    source_label = vlabel,
                    on_frame     = on_frame_cb,
                    on_fall      = on_fall_cb,
                    stop_flag    = lambda: st.session_state.stop_flag,
                )

                n = len(incidents)
                total_falls += n
                prog_bar.progress(1.0)
                if n > 0:
                    st.error(f"🚨 `{vname}` — {n} fall(s) detected")
                else:
                    st.success(f"✅ `{vname}` — no falls detected")

            overall_bar.progress(1.0, text="✅ All videos processed")

            # ── Final summary ─────────────────────────────────────────────
            st.markdown("---")
            st.markdown(f"### Summary")
            col_s1, col_s2, col_s3 = st.columns(3)
            col_s1.metric("Videos processed", len(video_queue))
            col_s2.metric("Total falls detected", total_falls)
            col_s3.metric("Clean videos", len(video_queue) - len({
                f["source"] for f in all_run_falls
            }))

            if total_falls > 0:
                st.error(
                    f"🚨 {total_falls} fall(s) saved to database. "
                    f"Check the **🚨 Admin Alerts** tab."
                )
            else:
                st.success("✅ All videos analysed — no falls detected.")

    else:
        st.info("👆 Upload videos or select the bundled sample above.")
        st.markdown("""
        ### How detection works
        ```
        Each video frame
          ↓  YOLO v11    — detect people
          ↓  ZonePool    — track by IoU (survives ID reassignments)
          ↓  State machine  NORMAL → CANDIDATE → FALL
          ↓  Instant path  ratio ≥ 1.4 + on floor → fire immediately
          ↓  SQLite DB   — save incident + snapshot
          ↓  Admin panel — 🚨 alert card per fall
        ```
        You can queue **multiple videos** — each processes one after the other,
        each with its own camera/room label.
        """)


# ══════════════════════════════════════════════════════════════════════════
#  TAB 2 — ADMIN ALERTS
# ══════════════════════════════════════════════════════════════════════════
with tab_alerts:
    st.header("🚨 Admin Alert Panel")

    # Always fresh from DB
    stats     = db.summary_stats()
    incidents = db.get_all_incidents(limit=200)

    # ── KPI row ───────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="kpi"><h2>{stats["total"]}</h2><p>Total Falls</p></div>',
                unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi"><h2 style="color:#ff7675">{stats["unacked"]}</h2>'
                f'<p>Unacknowledged</p></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="kpi"><h2 style="color:#55efc4">{stats["acked"]}</h2>'
                f'<p>Acknowledged</p></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="kpi"><h2>{stats["sources"]}</h2>'
                f'<p>Cameras</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Alert banner ──────────────────────────────────────────────────────
    if stats["unacked"] > 0:
        s = "S" if stats["unacked"] > 1 else ""
        st.markdown(
            f'<div class="fall-banner">'
            f'🚨 &nbsp; {stats["unacked"]} UNACKNOWLEDGED ALERT{s} &nbsp; 🚨'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

    # ── Bulk actions ──────────────────────────────────────────────────────
    col_a, col_b, _ = st.columns([1, 1, 2])
    if col_a.button("✅ Acknowledge all"):
        db.acknowledge_all()
        st.rerun()
    if col_b.button("🗑️ Clear all"):
        db.clear_all_incidents()
        st.rerun()

    # ── Incident cards ────────────────────────────────────────────────────
    if not incidents:
        st.info("No incidents yet. Run a video analysis to detect falls.")
    else:
        st.markdown(f"### Incident History — {len(incidents)} record(s)")

        for inc in incidents:          # already ordered newest-first from DB
            acked    = bool(inc.get("acknowledged"))
            css      = "inc-ok" if acked else "inc-fall"
            icon     = "✅" if acked else "🚨"
            angle_s  = f"{inc['angle']:.1f}°" if inc.get("angle") else "N/A"

            st.markdown(f'<div class="{css}">', unsafe_allow_html=True)
            col1, col2, col3 = st.columns([3, 2, 1])

            with col1:
                st.markdown(
                    f"**{icon} Incident #{inc['id']}** &nbsp;|&nbsp; "
                    f"📍 {inc.get('source','?')} &nbsp;|&nbsp; "
                    f"🕐 {inc.get('timestamp','?')}"
                )
                st.caption(
                    f"Video t={inc.get('time_in_video','?')}s &nbsp;|&nbsp; "
                    f"Ratio={inc.get('ratio','?')} &nbsp;|&nbsp; "
                    f"Angle={angle_s}"
                )
                if inc.get("notes"):
                    st.caption(f"📝 {inc['notes']}")

            with col2:
                snap = inc.get("snapshot", "")
                if snap and os.path.exists(snap):
                    st.image(snap, caption="Snapshot", width=200)
                else:
                    st.caption("No snapshot")

            with col3:
                if not acked:
                    # KEY FIX: use the database row id as the unique key
                    btn_key = f"ack_db_{inc['id']}"
                    if st.button("Acknowledge", key=btn_key):
                        db.acknowledge_incident(inc["id"])
                        st.rerun()
                else:
                    st.caption("Acknowledged ✅")

                del_key = f"del_db_{inc['id']}"
                if st.button("🗑️ Delete", key=del_key):
                    db.delete_incident(inc["id"])
                    st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

        # ── Export ────────────────────────────────────────────────────────
        df_exp = pd.DataFrame(incidents)
        st.download_button(
            "⬇️ Export CSV",
            df_exp.to_csv(index=False).encode(),
            "fall_incidents.csv",
            "text/csv",
        )


# ══════════════════════════════════════════════════════════════════════════
#  TAB 3 — STATISTICS
# ══════════════════════════════════════════════════════════════════════════
with tab_stats:
    st.header("📊 Incident Statistics")
    incidents_all = db.get_all_incidents(limit=5000)

    if not incidents_all:
        st.info("No incidents yet.")
    else:
        df = pd.DataFrame(incidents_all)
        df["datetime"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # ── Charts row 1 ──────────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            hourly = db.count_by_hour()
            if hourly:
                fig = px.bar(
                    pd.DataFrame(hourly), x="hour", y="count",
                    title="Falls by Hour of Day",
                    color="count", color_continuous_scale="Reds",
                    labels={"hour": "Hour", "count": "Falls"},
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            by_src = db.count_by_source()
            if by_src:
                fig = px.pie(
                    pd.DataFrame(by_src), names="source", values="count",
                    title="Falls by Camera / Room",
                    color_discrete_sequence=px.colors.sequential.Reds_r,
                    hole=0.4,
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
                st.plotly_chart(fig, use_container_width=True)

        # ── Cumulative timeline ────────────────────────────────────────────
        df_s = df.sort_values("datetime").reset_index(drop=True)
        df_s["cumulative"] = df_s.index + 1
        fig = px.line(
            df_s, x="datetime", y="cumulative",
            title="Cumulative Falls Over Time",
            markers=True,
            color_discrete_sequence=["#ff4b4b"],
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280)
        st.plotly_chart(fig, use_container_width=True)

        # ── Charts row 2 ──────────────────────────────────────────────────
        col3, col4 = st.columns(2)
        with col3:
            ack_counts = (
                df["acknowledged"]
                .map({0: "Pending", 1: "Acknowledged", False: "Pending", True: "Acknowledged"})
                .value_counts()
                .reset_index()
            )
            ack_counts.columns = ["Status", "Count"]
            fig = px.pie(
                ack_counts, names="Status", values="Count",
                title="Acknowledgement Status",
                color_discrete_map={"Acknowledged": "#0ab39c", "Pending": "#ff4b4b"},
                hole=0.4,
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280)
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            if "ratio" in df.columns and df["ratio"].notna().any():
                fig = px.histogram(
                    df, x="ratio",
                    title="Bbox Ratio at Detection",
                    color_discrete_sequence=["#ff4b4b"],
                    nbins=25,
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280)
                st.plotly_chart(fig, use_container_width=True)

        # ── Daily table ───────────────────────────────────────────────────
        daily = db.count_by_day()
        if daily:
            st.subheader("Daily breakdown")
            st.dataframe(pd.DataFrame(daily), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
#  TAB 4 — DATABASE VIEWER
# ══════════════════════════════════════════════════════════════════════════
with tab_db:
    st.header("🗄️ Database")
    st.markdown(f"**File:** `{db.DB_PATH}`")

    # Filters
    col_f1, col_f2, col_f3 = st.columns(3)
    all_sources = ["All"] + sorted({
        i["source"] for i in db.get_all_incidents(limit=5000) if i.get("source")
    })
    src_filter  = col_f1.selectbox("Filter by camera", all_sources)
    ack_filter  = col_f2.selectbox("Status", ["All", "Pending", "Acknowledged"])
    limit_val   = col_f3.number_input("Max rows", min_value=10, max_value=5000, value=100)

    source_arg = None if src_filter == "All" else src_filter
    acked_arg  = None
    if ack_filter == "Pending":
        acked_arg = False
    elif ack_filter == "Acknowledged":
        acked_arg = True

    rows = db.get_all_incidents(limit=int(limit_val), source=source_arg, acked=acked_arg)
    df_db = pd.DataFrame(rows)

    if df_db.empty:
        st.info("No records match the filter.")
    else:
        st.markdown(f"**{len(df_db)} record(s)**")
        # Make acknowledged human-readable
        if "acknowledged" in df_db.columns:
            df_db["acknowledged"] = df_db["acknowledged"].map(
                {0: "⏳ Pending", 1: "✅ Done", False: "⏳ Pending", True: "✅ Done"}
            )
        st.dataframe(df_db, use_container_width=True)

        st.download_button(
            "⬇️ Download as CSV",
            df_db.to_csv(index=False).encode(),
            "incidents_export.csv",
            "text/csv",
        )

    st.markdown("---")
    st.markdown("**Database schema**")
    st.code("""
CREATE TABLE incidents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT,       -- ISO-8601: 2026-11-15T21:40:00
    time_in_video REAL,       -- seconds into the video
    source        TEXT,       -- camera / room label
    ratio         REAL,       -- bbox width/height at detection
    angle         REAL,       -- torso angle in degrees (NULL if unavailable)
    snapshot      TEXT,       -- path to saved JPEG
    acknowledged  INTEGER,    -- 0=pending  1=acknowledged
    notes         TEXT        -- admin notes
);
    """, language="sql")


# ══════════════════════════════════════════════════════════════════════════
#  TAB 5 — ABOUT
# ══════════════════════════════════════════════════════════════════════════
with tab_about:
    st.header("ℹ️ System Documentation")
    st.markdown("""
    ## Fall Detection & Tracking — v3.0

    Designed for **elderly care homes, hospitals, and assisted-living facilities**.

    ---

    ### Pipeline

    ```
    Video Frame
        ↓
    YOLO v11  →  detect all people (bounding boxes + confidence)
        ↓
    ZonePool  →  match detections by IoU (survives ID reassignments)
        ↓
    Zone state machine (per person):
        NORMAL
          ↓  lying posture detected (ratio/angle/drop/height-shrink)
        CANDIDATE
          ↓  still down for confirm_s seconds  OR  ratio ≥ 1.4 on floor
        FALL  ←── 🚨 alert fires here
        ↓
    SQLite DB  →  incident saved (timestamp, source, ratio, snapshot)
        ↓
    Admin panel  →  🚨 alert card + acknowledge button
    ```

    ---

    ### Storage

    Every detected fall is saved to **`fall_detection.db`** (SQLite).
    The database persists across restarts and can be exported to CSV.

    | Column | Type | Description |
    |--------|------|-------------|
    | id | INTEGER | Auto-increment primary key |
    | timestamp | TEXT | Real-world datetime of detection |
    | time_in_video | REAL | Seconds into the video |
    | source | TEXT | Camera / room label |
    | ratio | REAL | Bounding-box width/height ratio |
    | angle | REAL | MediaPipe torso angle (° from vertical) |
    | snapshot | TEXT | Path to saved JPEG frame |
    | acknowledged | INTEGER | 0 = pending, 1 = admin acknowledged |
    | notes | TEXT | Optional admin notes |

    ---

    ### Technologies
    - **YOLOv11** — person detection
    - **ByteTrack + IoU Zone Matching** — robust tracking
    - **MediaPipe Pose** — torso angle estimation
    - **SQLite** — persistent incident database
    - **Streamlit + Plotly** — real-time dashboard

    ---
    **Author:** Elaa HMIDA · Visual Tracking · 2026
    """)
