# Fall Detection & Tracking — Admin Dashboard

## Project Structure

```
fall_detection/
  train_model.py      ← Train and evaluate all models
  predict.py          ← Use the model in code (single / sequence / CSV)
  dashboard.py        ← Streamlit admin dashboard (6 pages)
  models/
    fall_detector.pkl          ← Trained pipeline (scaler + Random Forest)
    fall_detector_vision.pkl   ← Vision-based model (URFall)
    model_metrics.json
    feature_importance.json
    confusion_matrix.png
    roc_curve.png
    model_comparison.png
```

---

## Quick Start

### Step 1 — Train the model
```bash
cd fall_detection
python train_model.py
```
Reads `data/Data_0.csv … data/Data_5.csv` and `data/urfall-cam0-*.csv`,
trains a Random Forest, compares 4 classifiers, and saves all artefacts in `models/`.

### Step 2 — Launch the dashboard
```bash
streamlit run dashboard.py
```
Open **http://localhost:8501** in your browser.

---

## How to Use the Model in Code

### Option A — Run the demo
```bash
python predict.py
```
Runs 4 built-in examples: single reading, single fall, sequence, and CSV batch.

---

### Option B — Import `predict()` in your own script

```python
from predict import predict

# 1. Single reading
result = predict(acc=3500.0, gyro=4000.0)
print(result)
# → {'prediction': 0, 'probability': 0.204, 'label': 'Normal'}

# 2. Single fall event
result = predict(acc=12000.0, gyro=25000.0)
print(result['label'], result['probability'])
# → Fall  0.37

# 3. List of readings (sequence — uses rolling context, more accurate)
acc_readings  = [2500, 2800, 11500, 14000, 3200]
gyro_readings = [3100, 3500, 22000, 28000, 4000]
result = predict(acc=acc_readings, gyro=gyro_readings)
print(result['label'])
# → ['Normal', 'Normal', 'Fall', 'Fall', 'Fall']
print(result['probability'])
# → [0.0868, 0.0785, 0.98, 0.9967, 0.9719]
```

**What `predict()` returns:**

| Key | Type | Description |
|-----|------|-------------|
| `prediction` | `int` or `list[int]` | `0` = Normal, `1` = Fall |
| `probability` | `float` or `list[float]` | Fall probability (0–1) |
| `label` | `str` or `list[str]` | `"Normal"` or `"Fall"` |

---

### Option C — Predict from a CSV file

```python
from predict import predict_csv

df = predict_csv("data/Data_0.csv")
# Saves Data_0_predictions.csv automatically
# Returns DataFrame with added columns: Prediction, Fall_Prob, Predicted_Class
```

Your CSV must have at least these two columns:

| Column | Unit | Example |
|--------|------|---------|
| `Acceleration` | mg (milli-g) | `3500.0` |
| `AngularVelocity` | mdps | `4000.0` |

---

### Option D — Load the model manually (full control)

```python
import joblib, json, numpy as np

model    = joblib.load("models/fall_detector.pkl")   # Pipeline: scaler + RF
features = json.load(open("models/feature_names.json"))

# Build your 12-feature vector manually
# [Acceleration, AngularVelocity, acc_magnitude, gyro_magnitude,
#  acc_gyro_ratio, combined_mag, acc_rolling_mean, acc_rolling_std,
#  gyro_rolling_mean, gyro_rolling_std, acc_diff, gyro_diff]
X = np.array([[3500, 4000, 3500, 4000, 0.875, 5315, 3500, 0, 4000, 0, 0, 0]])

pred  = model.predict(X)[0]           # 0 or 1
prob  = model.predict_proba(X)[0][1]  # fall probability
print("Fall" if pred == 1 else "Normal", f"({prob:.2%})")
```

---

## Model Performance

| Metric | Sensor Model | Vision Model |
|--------|-------------|--------------|
| Accuracy | 87.8% | 93.8% |
| Precision | 71.9% | 91.6% |
| Recall | 60.1% | 83.8% |
| F1 Score | 65.5% | 87.5% |
| ROC AUC | **88.9%** | — |
| 5-Fold CV F1 | 86.9% ± 0.7% | — |

**Model comparison (sensor data):**

| Algorithm | Accuracy | F1 | Recall |
|-----------|----------|----|--------|
| Random Forest ✅ | 87.4% | 64.0% | 58.2% |
| Gradient Boosting | 87.5% | 58.9% | 46.4% |
| SVM (RBF) | 83.0% | 63.4% | 76.5% |
| Logistic Regression | 69.5% | 37.3% | 47.1% |

---

## Dashboard Pages

| Page | What you can do |
|------|----------------|
| 🏠 Overview | KPIs, class distribution, time-series, per-file stats |
| 📊 Data Explorer | Filter by file/class, time series, histograms, scatter, correlation |
| 🤖 Model Performance | Metrics cards, confusion matrix, feature importance, model comparison |
| 🎯 Live Prediction | Type Acc + Gyro → instant risk gauge; upload CSV for batch predictions |
| 🎥 URFall Analysis | Vision features per scenario, distribution plots |
| 📋 Dataset Summary | Full documentation and statistics for all datasets |

---

## Data Sources

| File | Records | Description |
|------|---------|-------------|
| `Data_0 … Data_5.csv` | 3,963 | IMU sensor: Acceleration, AngularVelocity, State (0/1) |
| `urfall-cam0-falls.csv` | 2,995 | Camera features for fall events |
| `urfall-cam0-adls.csv` | 8,549 | Camera features for ADL (normal activities) |
| `aligned_manifest_clip16_stride4.csv` | — | Multi-camera (8 cams) clip manifest |
