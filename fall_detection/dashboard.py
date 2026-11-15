"""
Fall Detection – Admin Dashboard
=================================
Run:
    streamlit run dashboard.py

Pages
-----
  1. Overview / KPIs
  2. Data Explorer
  3. Model Performance
  4. Live Prediction
  5. URFall Analysis
"""

import os, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────
BASE_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# ── Page config ──────────────────────────────
st.set_page_config(
    page_title="Fall Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: linear-gradient(135deg,#1e3a5f 0%,#2d6a9f 100%);
    border-radius:12px; padding:20px; color:white; text-align:center;
    box-shadow:0 4px 15px rgba(0,0,0,.3);
  }
  .metric-card h2 {margin:0;font-size:2.4rem;}
  .metric-card p  {margin:4px 0 0;font-size:.9rem;opacity:.85;}
  .fall-alert {
    background:#ff4b4b22;border:2px solid #ff4b4b;border-radius:8px;
    padding:12px 16px;color:#ff4b4b;font-weight:600;
  }
  .normal-alert {
    background:#0ab39c22;border:2px solid #0ab39c;border-radius:8px;
    padding:12px 16px;color:#0ab39c;font-weight:600;
  }
  .stTabs [data-baseweb="tab-list"] {gap:8px;}
  .stTabs [data-baseweb="tab"] {
    background:#1e3a5f;border-radius:8px 8px 0 0;color:white;
  }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
#  Helpers / cached loaders
# ═══════════════════════════════════════════════

@st.cache_data
def load_sensor_data_all():
    frames = []
    for i in range(6):
        path = os.path.join(BASE_DIR, f"Data_{i}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["source"] = f"Data_{i}"
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def load_urfall_data():
    cols = ["scenario","frame","label_raw",
            "ratio_w_h","ratio_d_b","std_diff",
            "angle","sfm","motion_x","motion_y","optical_flow"]
    frames = []
    for fname, label in [("urfall-cam0-falls.csv", 1), ("urfall-cam0-adls.csv", 0)]:
        path = os.path.join(BASE_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path, header=None, names=cols)
            df["fall_label"] = label
            df["class_name"] = "Fall" if label == 1 else "Normal"
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data
def load_manifest():
    path = os.path.join(BASE_DIR, "aligned_manifest_clip16_stride4.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_resource
def load_model():
    path = os.path.join(MODEL_DIR, "fall_detector.pkl")
    if not os.path.exists(path):
        return None
    import joblib
    return joblib.load(path)


@st.cache_data
def load_metrics():
    path = os.path.join(MODEL_DIR, "model_metrics.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_feature_importance():
    path = os.path.join(MODEL_DIR, "feature_importance.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_feature_names():
    path = os.path.join(MODEL_DIR, "feature_names.json")
    if not os.path.exists(path):
        return ["Acceleration", "AngularVelocity"]
    with open(path) as f:
        return json.load(f)


def engineer_features(acc, gyro):
    """Return feature vector matching training features."""
    acc_mag  = abs(acc)
    gyro_mag = abs(gyro)
    ratio    = acc / (gyro if gyro != 0 else 1e-9)
    combined = (acc**2 + gyro**2) ** 0.5
    return np.array([[
        acc, gyro,
        acc_mag, gyro_mag,
        ratio, combined,
        acc, 0.0,   # rolling mean / std ≈ single value
        gyro, 0.0,
        0.0, 0.0,   # diff ≈ 0 for single-point inference
    ]])


# ═══════════════════════════════════════════════
#  Sidebar navigation
# ═══════════════════════════════════════════════

st.sidebar.image("https://img.icons8.com/fluency/96/fall-detector.png", width=80)
st.sidebar.title("🛡️ Fall Detection")
st.sidebar.markdown("**Admin Dashboard**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📊 Data Explorer", "🤖 Model Performance",
     "🎯 Live Prediction", "🎥 URFall Analysis", "📋 Dataset Summary"],
    label_visibility="collapsed",
)

# ── Model status badge ───────────────────────
model = load_model()
if model is not None:
    st.sidebar.success("✅ Model loaded")
else:
    st.sidebar.warning("⚠️ Model not trained yet")
    st.sidebar.info("Run `python train_model.py` first.")

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset files**")
for i in range(6):
    p = os.path.join(BASE_DIR, f"Data_{i}.csv")
    icon = "✅" if os.path.exists(p) else "❌"
    st.sidebar.markdown(f"{icon} Data_{i}.csv")

st.sidebar.markdown("---")
st.sidebar.caption("Elaa HMIDA · Fall Detection & Tracking · 2026")


# ═══════════════════════════════════════════════
#  PAGE 1 – OVERVIEW
# ═══════════════════════════════════════════════

if page == "🏠 Overview":
    st.title("🛡️ Fall Detection – Admin Dashboard")
    st.markdown("Real-time monitoring, model insights and fall-event analytics.")
    st.markdown("---")

    sensor_df = load_sensor_data_all()
    metrics   = load_metrics()

    # ── KPI row ──
    c1, c2, c3, c4 = st.columns(4)
    total  = len(sensor_df)
    n_fall = int((sensor_df["State"] == 1).sum()) if not sensor_df.empty else 0
    n_norm = total - n_fall

    model_acc = metrics.get("sensor_model", {}).get("accuracy", None)
    model_f1  = metrics.get("sensor_model", {}).get("f1_score", None)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <h2>{total:,}</h2>
          <p>Total Sensor Records</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
          <h2 style="color:#ff7675">{n_fall:,}</h2>
          <p>Fall Events Detected</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
          <h2 style="color:#55efc4">{n_norm:,}</h2>
          <p>Normal Activity</p>
        </div>""", unsafe_allow_html=True)
    with c4:
        acc_txt = f"{model_acc*100:.1f}%" if model_acc else "N/A"
        st.markdown(f"""
        <div class="metric-card">
          <h2>{acc_txt}</h2>
          <p>Model Accuracy</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row ──
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Class Distribution")
        if not sensor_df.empty:
            dist = sensor_df["State"].value_counts().reset_index()
            dist.columns = ["State", "Count"]
            dist["Label"] = dist["State"].map({0: "Normal", 1: "Fall"})
            fig = px.pie(dist, values="Count", names="Label",
                         color="Label",
                         color_discrete_map={"Normal":"#0ab39c","Fall":"#ff4b4b"},
                         hole=0.45)
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(margin=dict(t=10,b=10,l=0,r=0), height=300,
                              showlegend=True, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Acceleration Over Time (Data_0)")
        p0 = os.path.join(BASE_DIR, "Data_0.csv")
        if os.path.exists(p0):
            d0 = pd.read_csv(p0)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d0["Time"], y=d0["Acceleration"],
                                     mode="lines", name="Acceleration",
                                     line=dict(color="#4C72B0", width=1.5)))
            fig.add_trace(go.Scatter(x=d0["Time"], y=d0["AngularVelocity"],
                                     mode="lines", name="Angular Velocity",
                                     line=dict(color="#DD8452", width=1.5)))
            # Mark falls
            falls = d0[d0["State"] == 1]
            if not falls.empty:
                fig.add_trace(go.Scatter(x=falls["Time"], y=falls["Acceleration"],
                                         mode="markers", name="Fall",
                                         marker=dict(color="red", size=8, symbol="x")))
            fig.update_layout(height=300, margin=dict(t=10,b=10,l=0,r=0),
                              paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0.05)",
                              xaxis_title="Time (ms)", yaxis_title="Value")
            st.plotly_chart(fig, use_container_width=True)

    # ── Model performance summary ──
    st.subheader("Model Performance Summary")
    if metrics:
        sm = metrics.get("sensor_model", {})
        m_col = st.columns(5)
        for col, (k, label) in zip(m_col, [
            ("accuracy","Accuracy"),("precision","Precision"),
            ("recall","Recall"),("f1_score","F1 Score"),("roc_auc","ROC AUC")
        ]):
            val = sm.get(k)
            col.metric(label, f"{val*100:.1f}%" if val else "—")

        # Cross-validation
        cv_mean = sm.get("cv_f1_mean")
        cv_std  = sm.get("cv_f1_std")
        if cv_mean:
            st.info(f"**5-Fold Cross-Validation F1:** {cv_mean:.4f} ± {cv_std:.4f}")
    else:
        st.warning("No metrics found. Train the model first.")

    # ── Dataset per file ──
    st.subheader("Per-File Statistics")
    if not sensor_df.empty:
        rows = []
        for src in sorted(sensor_df["source"].unique()):
            sub = sensor_df[sensor_df["source"] == src]
            rows.append({
                "File"        : src,
                "Records"     : len(sub),
                "Fall Events" : int((sub["State"] == 1).sum()),
                "Normal"      : int((sub["State"] == 0).sum()),
                "Avg Acc."    : round(sub["Acceleration"].mean(), 2),
                "Avg Gyro"    : round(sub["AngularVelocity"].mean(), 2),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ═══════════════════════════════════════════════
#  PAGE 2 – DATA EXPLORER
# ═══════════════════════════════════════════════

elif page == "📊 Data Explorer":
    st.title("📊 Sensor Data Explorer")
    sensor_df = load_sensor_data_all()

    if sensor_df.empty:
        st.error("No sensor data found.")
        st.stop()

    # Sidebar filters
    st.sidebar.markdown("### Filters")
    sources = st.sidebar.multiselect("Data Files", sorted(sensor_df["source"].unique()),
                                     default=sorted(sensor_df["source"].unique()))
    state_filter = st.sidebar.multiselect("State", [0, 1], default=[0, 1],
                                           format_func=lambda x: "Normal" if x == 0 else "Fall")

    filtered = sensor_df[
        (sensor_df["source"].isin(sources)) &
        (sensor_df["State"].isin(state_filter))
    ]

    st.markdown(f"**Showing {len(filtered):,} of {len(sensor_df):,} records**")

    tab1, tab2, tab3, tab4 = st.tabs(["Time Series", "Distributions", "Correlation", "Raw Data"])

    with tab1:
        col_sel = st.selectbox("Select dataset", sources)
        sub = filtered[filtered["source"] == col_sel].reset_index(drop=True)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=("Acceleration", "Angular Velocity"))
        colors = sub["State"].map({0: "#0ab39c", 1: "#ff4b4b"})
        fig.add_trace(go.Scatter(x=sub["Time"], y=sub["Acceleration"],
                                 mode="lines", name="Acceleration",
                                 line=dict(color="#4C72B0")), row=1, col=1)
        fig.add_trace(go.Scatter(x=sub["Time"], y=sub["AngularVelocity"],
                                 mode="lines", name="Angular Velocity",
                                 line=dict(color="#DD8452")), row=2, col=1)
        # Overlay fall events
        fall_sub = sub[sub["State"] == 1]
        if not fall_sub.empty:
            fig.add_trace(go.Scatter(x=fall_sub["Time"], y=fall_sub["Acceleration"],
                                     mode="markers", name="Fall Event",
                                     marker=dict(color="red", size=8, symbol="x-thin",
                                                 line=dict(width=2))), row=1, col=1)
        fig.update_layout(height=450, margin=dict(t=30,b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(filtered, x="Acceleration", color=filtered["State"].map({0:"Normal",1:"Fall"}),
                               nbins=50, barmode="overlay",
                               color_discrete_map={"Normal":"#0ab39c","Fall":"#ff4b4b"},
                               title="Acceleration Distribution",
                               labels={"color":"Class"})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(filtered, x="AngularVelocity",
                               color=filtered["State"].map({0:"Normal",1:"Fall"}),
                               nbins=50, barmode="overlay",
                               color_discrete_map={"Normal":"#0ab39c","Fall":"#ff4b4b"},
                               title="Angular Velocity Distribution",
                               labels={"color":"Class"})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(filtered, x="Acceleration", y="AngularVelocity",
                         color=filtered["State"].map({0:"Normal",1:"Fall"}),
                         opacity=0.5,
                         color_discrete_map={"Normal":"#0ab39c","Fall":"#ff4b4b"},
                         title="Acceleration vs Angular Velocity",
                         labels={"color":"Class"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        num_cols = ["Acceleration", "AngularVelocity", "State", "Sequence"]
        num_df = filtered[[c for c in num_cols if c in filtered.columns]]
        corr = num_df.corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        title="Feature Correlation Matrix")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.dataframe(filtered.head(500), use_container_width=True)
        csv = filtered.to_csv(index=False).encode()
        st.download_button("⬇️ Download filtered CSV", csv,
                           "filtered_data.csv", "text/csv")


# ═══════════════════════════════════════════════
#  PAGE 3 – MODEL PERFORMANCE
# ═══════════════════════════════════════════════

elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance & Evaluation")
    metrics = load_metrics()
    fi      = load_feature_importance()

    if not metrics:
        st.warning("No model metrics found. Run `python train_model.py` first.")
        st.stop()

    sm = metrics.get("sensor_model", {})

    # ── Metric cards ──
    st.subheader("Sensor-Based Model")
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (k, label) in zip([c1,c2,c3,c4,c5], [
        ("accuracy","Accuracy"),("precision","Precision"),
        ("recall","Recall"),("f1_score","F1 Score"),("roc_auc","ROC AUC")
    ]):
        val = sm.get(k)
        col.metric(label, f"{val*100:.2f}%" if val else "—")

    cv_mean = sm.get("cv_f1_mean")
    cv_std  = sm.get("cv_f1_std")
    if cv_mean:
        st.success(f"🔄 5-Fold Cross-Validation F1: **{cv_mean:.4f} ± {cv_std:.4f}**")

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["Confusion Matrix", "Feature Importance",
                                       "Model Comparison", "Saved Plots"])

    with tab1:
        cm = sm.get("confusion_matrix", [[0,0],[0,0]])
        cm_arr = np.array(cm)
        labels = ["Normal", "Fall"]

        fig = px.imshow(cm_arr, text_auto=True,
                        x=labels, y=labels,
                        color_continuous_scale="Blues",
                        title="Confusion Matrix")
        fig.update_xaxes(title="Predicted")
        fig.update_yaxes(title="Actual")
        fig.update_layout(height=350, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # Derived metrics from CM
        if cm_arr.shape == (2, 2):
            tn, fp, fn, tp = cm_arr.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            npv         = tn / (tn + fn) if (tn + fn) > 0 else 0
            st.info(f"**Specificity:** {specificity:.4f}   |   **NPV:** {npv:.4f}   |   "
                    f"**TP:** {tp}   **FP:** {fp}   **TN:** {tn}   **FN:** {fn}")

    with tab2:
        if fi:
            fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
            fi_df = fi_df.sort_values("Importance", ascending=True)
            fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale="viridis",
                         title="Feature Importance (Random Forest)")
            fig.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)",
                              yaxis_title="", xaxis_title="Importance Score")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Feature importance not available.")

    with tab3:
        comp = metrics.get("model_comparison", {})
        if comp:
            rows = []
            for name, res in comp.items():
                rows.append({
                    "Model"    : name,
                    "Accuracy" : res.get("accuracy", 0),
                    "F1 Score" : res.get("f1", 0),
                    "Recall"   : res.get("recall", 0),
                })
            comp_df = pd.DataFrame(rows)

            fig = go.Figure()
            for metric_col, color in [("Accuracy","#4C72B0"),("F1 Score","#DD8452"),("Recall","#55A868")]:
                fig.add_trace(go.Bar(
                    name=metric_col, x=comp_df["Model"], y=comp_df[metric_col],
                    marker_color=color
                ))
            fig.update_layout(barmode="group", height=380,
                              title="Model Comparison",
                              paper_bgcolor="rgba(0,0,0,0)",
                              yaxis_range=[0, 1.05])
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(comp_df.set_index("Model"), use_container_width=True)

        # Training info
        ti = metrics.get("training_info", {})
        if ti:
            st.markdown("**Training Info**")
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Total Samples", ti.get("total_samples", "—"))
            col_b.metric("Features",      ti.get("features", "—"))
            col_c.metric("Test Samples",  ti.get("test_samples", "—"))

    with tab4:
        c1, c2 = st.columns(2)
        cm_img   = os.path.join(MODEL_DIR, "confusion_matrix.png")
        roc_img  = os.path.join(MODEL_DIR, "roc_curve.png")
        comp_img = os.path.join(MODEL_DIR, "model_comparison.png")

        with c1:
            if os.path.exists(cm_img):
                st.image(cm_img, caption="Confusion Matrix", use_container_width=True)
            if os.path.exists(comp_img):
                st.image(comp_img, caption="Model Comparison", use_container_width=True)
        with c2:
            if os.path.exists(roc_img):
                st.image(roc_img, caption="ROC Curve", use_container_width=True)

    # Vision model card
    vm = metrics.get("vision_model")
    if vm:
        st.markdown("---")
        st.subheader("Vision-Based Model (URFall)")
        vc1, vc2, vc3, vc4 = st.columns(4)
        vc1.metric("Accuracy",  f"{vm.get('accuracy', 0)*100:.2f}%")
        vc2.metric("Precision", f"{vm.get('precision', 0)*100:.2f}%")
        vc3.metric("Recall",    f"{vm.get('recall', 0)*100:.2f}%")
        vc4.metric("F1 Score",  f"{vm.get('f1_score', 0)*100:.2f}%")


# ═══════════════════════════════════════════════
#  PAGE 4 – LIVE PREDICTION
# ═══════════════════════════════════════════════

elif page == "🎯 Live Prediction":
    st.title("🎯 Live Fall Prediction")
    st.markdown("Enter sensor readings or upload a CSV for batch prediction.")

    model = load_model()
    if model is None:
        st.error("Model not found. Please run `python train_model.py` first.")
        st.stop()

    tab1, tab2 = st.tabs(["Single Prediction", "Batch CSV Upload"])

    with tab1:
        st.subheader("Manual Input")
        col1, col2 = st.columns(2)
        with col1:
            acc  = st.number_input("Acceleration (mg)", value=3500.0, step=10.0)
        with col2:
            gyro = st.number_input("Angular Velocity (mdps)", value=4000.0, step=10.0)

        st.markdown("*Typical fall: Acceleration spike > 8000 mg, rapid angular change*")

        if st.button("🔮 Predict", type="primary"):
            features = load_feature_names()
            X_input = engineer_features(acc, gyro)

            # Pad / trim to match feature count
            n_features = len(features)
            if X_input.shape[1] < n_features:
                X_input = np.pad(X_input, ((0,0),(0,n_features - X_input.shape[1])))
            elif X_input.shape[1] > n_features:
                X_input = X_input[:, :n_features]

            prediction = model.predict(X_input)[0]
            try:
                proba = model.predict_proba(X_input)[0]
                fall_prob = proba[1] if len(proba) > 1 else proba[0]
            except Exception:
                fall_prob = float(prediction)

            if prediction == 1:
                st.markdown(f"""
                <div class="fall-alert">
                  🚨 FALL DETECTED!<br>
                  Confidence: {fall_prob*100:.1f}%
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="normal-alert">
                  ✅ Normal Activity<br>
                  Fall probability: {fall_prob*100:.1f}%
                </div>""", unsafe_allow_html=True)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=fall_prob * 100,
                title={"text": "Fall Risk (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ff4b4b" if prediction == 1 else "#0ab39c"},
                    "steps": [
                        {"range": [0,  33], "color": "#d4edda"},
                        {"range": [33, 66], "color": "#fff3cd"},
                        {"range": [66,100], "color": "#f8d7da"},
                    ],
                    "threshold": {"line": {"color": "red","width": 3}, "value": 70}
                }
            ))
            fig.update_layout(height=280, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Batch Prediction from CSV")
        st.markdown("Upload a CSV with at least `Acceleration` and `AngularVelocity` columns.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            st.write(f"Loaded {len(batch_df)} rows")
            st.dataframe(batch_df.head(), use_container_width=True)

            if "Acceleration" in batch_df.columns and "AngularVelocity" in batch_df.columns:
                features = load_feature_names()
                n_features = len(features)

                rows_pred = []
                for _, row in batch_df.iterrows():
                    X = engineer_features(row["Acceleration"], row["AngularVelocity"])
                    if X.shape[1] < n_features:
                        X = np.pad(X, ((0,0),(0,n_features - X.shape[1])))
                    elif X.shape[1] > n_features:
                        X = X[:, :n_features]
                    pred = model.predict(X)[0]
                    try:
                        prob = model.predict_proba(X)[0][1]
                    except Exception:
                        prob = float(pred)
                    rows_pred.append({"Prediction": int(pred),
                                      "Fall_Prob": round(prob, 4),
                                      "Class": "Fall" if pred == 1 else "Normal"})

                result_df = batch_df.copy()
                pred_df   = pd.DataFrame(rows_pred)
                result_df["Prediction"]  = pred_df["Prediction"].values
                result_df["Fall_Prob"]   = pred_df["Fall_Prob"].values
                result_df["Class"]       = pred_df["Class"].values

                n_falls = int((result_df["Prediction"] == 1).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Records", len(result_df))
                c2.metric("Falls Detected", n_falls)
                c3.metric("Normal",         len(result_df) - n_falls)

                st.dataframe(result_df.style.apply(
                    lambda x: ["background-color:#ff4b4b33" if v == "Fall"
                                else "background-color:#0ab39c22" for v in x],
                    subset=["Class"]
                ), use_container_width=True)

                csv_out = result_df.to_csv(index=False).encode()
                st.download_button("⬇️ Download predictions", csv_out,
                                   "predictions.csv", "text/csv")
            else:
                st.error("CSV must contain `Acceleration` and `AngularVelocity` columns.")


# ═══════════════════════════════════════════════
#  PAGE 5 – URFALL ANALYSIS
# ═══════════════════════════════════════════════

elif page == "🎥 URFall Analysis":
    st.title("🎥 URFall Dataset Analysis")
    ur_df = load_urfall_data()

    if ur_df.empty:
        st.error("URFall data not found.")
        st.stop()

    st.markdown(f"**{len(ur_df):,} frames** across {ur_df['scenario'].nunique()} scenarios")

    tab1, tab2, tab3 = st.tabs(["Overview", "Feature Distributions", "Scenario Detail"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Frames",    len(ur_df))
        c2.metric("Fall Frames",     int((ur_df["fall_label"]==1).sum()))
        c3.metric("Normal Frames",   int((ur_df["fall_label"]==0).sum()))

        fig = px.pie(ur_df, names="class_name",
                     color="class_name",
                     color_discrete_map={"Fall":"#ff4b4b","Normal":"#0ab39c"},
                     title="Fall vs Normal Distribution",
                     hole=0.4)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Scenario counts
        sc_df = ur_df.groupby(["scenario","class_name"]).size().reset_index(name="count")
        fig = px.bar(sc_df, x="scenario", y="count", color="class_name",
                     barmode="group",
                     color_discrete_map={"Fall":"#ff4b4b","Normal":"#0ab39c"},
                     title="Frames per Scenario")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=350,
                          xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        feature_sel = st.selectbox(
            "Feature", ["ratio_w_h","ratio_d_b","std_diff",
                        "angle","sfm","motion_x","motion_y","optical_flow"]
        )
        fig = px.histogram(ur_df, x=feature_sel, color="class_name",
                           nbins=60, barmode="overlay", opacity=0.75,
                           color_discrete_map={"Fall":"#ff4b4b","Normal":"#0ab39c"},
                           title=f"{feature_sel} Distribution by Class")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=320)
        st.plotly_chart(fig, use_container_width=True)

        # Correlation heatmap
        num_cols = ["ratio_w_h","ratio_d_b","std_diff","angle","sfm",
                    "motion_x","motion_y","optical_flow","fall_label"]
        corr = ur_df[num_cols].corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        title="Feature Correlation (URFall)")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=400)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        scenarios = sorted(ur_df["scenario"].unique())
        sel_sc = st.selectbox("Select Scenario", scenarios)
        sub_sc = ur_df[ur_df["scenario"] == sel_sc].reset_index(drop=True)
        st.markdown(f"**{len(sub_sc)} frames** | Class: **{sub_sc['class_name'].iloc[0]}**")

        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=("Aspect Ratio", "Angle",
                                            "Motion X", "Optical Flow"))
        for idx, (feat, r, c) in enumerate([
            ("ratio_w_h",1,1), ("angle",1,2), ("motion_x",2,1), ("optical_flow",2,2)
        ]):
            fig.add_trace(go.Scatter(
                x=sub_sc["frame"], y=sub_sc[feat],
                mode="lines", name=feat,
                line=dict(color="#4C72B0")
            ), row=r, col=c)
        fig.update_layout(height=400, paper_bgcolor="rgba(0,0,0,0)",
                          margin=dict(t=30,b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub_sc.head(100), use_container_width=True)


# ═══════════════════════════════════════════════
#  PAGE 6 – DATASET SUMMARY
# ═══════════════════════════════════════════════

elif page == "📋 Dataset Summary":
    st.title("📋 Dataset Summary & Documentation")

    sensor_df = load_sensor_data_all()
    ur_df     = load_urfall_data()
    manifest  = load_manifest()

    tab1, tab2, tab3 = st.tabs(["Sensor Data", "URFall Dataset", "Manifest (Clip16)"])

    with tab1:
        st.subheader("Sensor Dataset (Data_0 – Data_5)")
        st.markdown("""
        **Source:** Wearable IMU sensor readings  
        **Features:** Acceleration (mg), Angular Velocity (mdps), State label  
        **Task:** Binary classification — Normal (0) vs Fall (1)
        """)
        if not sensor_df.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Records", len(sensor_df))
                st.metric("Fall Records",  int((sensor_df["State"]==1).sum()))
                st.metric("Normal Records",int((sensor_df["State"]==0).sum()))
            with col2:
                st.metric("Files",         sensor_df["source"].nunique())
                st.metric("Avg Acc.",      f"{sensor_df['Acceleration'].mean():.1f}")
                st.metric("Avg Gyro",      f"{sensor_df['AngularVelocity'].mean():.1f}")
            st.dataframe(sensor_df.describe(), use_container_width=True)

    with tab2:
        st.subheader("URFall Camera Dataset")
        st.markdown("""
        **Source:** URegina Fall Detection Dataset  
        **Modality:** Depth + RGB cameras  
        **Features:** Bounding-box ratios, angle, SFM, optical flow  
        **Task:** Fall vs ADL (Activities of Daily Living)
        """)
        if not ur_df.empty:
            st.dataframe(ur_df.describe(), use_container_width=True)
            st.dataframe(ur_df.head(50), use_container_width=True)

    with tab3:
        st.subheader("Multi-Camera Manifest (clip16, stride4)")
        st.markdown("""
        **Source:** Multi-view fall dataset  
        **Cameras:** 8 synchronized cameras  
        **Labels:** `binary_fall_label` (0 = no fall, 1 = fall)
        """)
        if not manifest.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Clips",    len(manifest))
            c2.metric("Fall Clips",     int((manifest["binary_fall_label"]==1).sum()))
            c3.metric("Normal Clips",   int((manifest["binary_fall_label"]==0).sum()))

            fig = px.histogram(manifest, x="split", color="binary_fall_label",
                               barmode="group",
                               color_discrete_map={0:"#0ab39c",1:"#ff4b4b"},
                               title="Train/Test Split Distribution",
                               labels={"binary_fall_label":"Fall"})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(manifest.head(100), use_container_width=True)
