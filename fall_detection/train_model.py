"""
Fall Detection Model Training
==============================
Trains a Random Forest classifier on sensor data (Data_0.csv – Data_5.csv)
and also prepares features from the URFall camera-based dataset.

Outputs
-------
  models/fall_detector.pkl      – trained pipeline (scaler + RF)
  models/model_metrics.json     – accuracy, precision, recall, F1, confusion matrix
  models/feature_importance.json
"""

import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

warnings.filterwarnings("ignore")

BASE_DIR   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODEL_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1.  Load sensor CSV files  (Data_0 … Data_5)
# ─────────────────────────────────────────────

def load_sensor_data():
    """Load Data_0.csv … Data_5.csv with columns Acceleration, AngularVelocity, State."""
    frames = []
    for i in range(6):
        path = os.path.join(BASE_DIR, f"Data_{i}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["source"] = f"Data_{i}"
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No Data_*.csv files found in workspace root.")
    return pd.concat(frames, ignore_index=True)


def load_urfall_data():
    """Load URFall camera-based features (falls + ADLs)."""
    falls_path = os.path.join(BASE_DIR, "urfall-cam0-falls.csv")
    adls_path  = os.path.join(BASE_DIR, "urfall-cam0-adls.csv")

    cols = ["scenario","frame","label_raw",
            "ratio_w_h","ratio_d_b","std_diff",
            "angle","sfm",
            "motion_x","motion_y","optical_flow"]

    frames = []
    if os.path.exists(falls_path):
        df = pd.read_csv(falls_path, header=None, names=cols)
        df["fall_label"] = 1
        frames.append(df)
    if os.path.exists(adls_path):
        df = pd.read_csv(adls_path, header=None, names=cols)
        df["fall_label"] = 0
        frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────
# 2.  Feature engineering
# ─────────────────────────────────────────────

def engineer_sensor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features from raw sensor readings."""
    df = df.copy()

    # Magnitude features
    df["acc_magnitude"]  = df["Acceleration"].abs()
    df["gyro_magnitude"] = df["AngularVelocity"].abs()

    # Ratio / combined
    df["acc_gyro_ratio"] = df["Acceleration"] / (df["AngularVelocity"].replace(0, 1e-9))
    df["combined_mag"]   = np.sqrt(df["Acceleration"]**2 + df["AngularVelocity"]**2)

    # Rolling statistics (window=3) – gives temporal context
    df["acc_rolling_mean"]  = df["Acceleration"].rolling(3, min_periods=1).mean()
    df["acc_rolling_std"]   = df["Acceleration"].rolling(3, min_periods=1).std().fillna(0)
    df["gyro_rolling_mean"] = df["AngularVelocity"].rolling(3, min_periods=1).mean()
    df["gyro_rolling_std"]  = df["AngularVelocity"].rolling(3, min_periods=1).std().fillna(0)

    # Difference features
    df["acc_diff"]  = df["Acceleration"].diff().fillna(0)
    df["gyro_diff"] = df["AngularVelocity"].diff().fillna(0)

    return df


def build_sensor_dataset(df: pd.DataFrame):
    df = engineer_sensor_features(df)
    feature_cols = [
        "Acceleration", "AngularVelocity",
        "acc_magnitude", "gyro_magnitude",
        "acc_gyro_ratio", "combined_mag",
        "acc_rolling_mean", "acc_rolling_std",
        "gyro_rolling_mean", "gyro_rolling_std",
        "acc_diff", "gyro_diff",
    ]
    X = df[feature_cols].values
    y = df["State"].values
    return X, y, feature_cols


def build_vision_dataset(df: pd.DataFrame):
    feature_cols = ["ratio_w_h","ratio_d_b","std_diff","angle",
                    "sfm","motion_x","motion_y","optical_flow"]
    X = df[feature_cols].fillna(0).values
    y = df["fall_label"].values
    return X, y, feature_cols


# ─────────────────────────────────────────────
# 3.  Train & evaluate
# ─────────────────────────────────────────────

def evaluate_model(clf, X_train, X_test, y_train, y_test, feature_names, label="sensor"):
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred).tolist()
    rep  = classification_report(y_test, y_pred, output_dict=True)

    # ROC AUC if binary
    auc = None
    try:
        y_prob = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
    except Exception:
        pass

    # Cross-validation
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="f1_weighted")

    print(f"\n{'='*50}")
    print(f"  Results for: {label}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    if auc:
        print(f"  ROC AUC   : {auc:.4f}")
    print(f"  CV F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    metrics = {
        "label"      : label,
        "accuracy"   : round(acc,  4),
        "precision"  : round(prec, 4),
        "recall"     : round(rec,  4),
        "f1_score"   : round(f1,   4),
        "roc_auc"    : round(auc, 4) if auc else None,
        "cv_f1_mean" : round(float(cv_scores.mean()), 4),
        "cv_f1_std"  : round(float(cv_scores.std()),  4),
        "confusion_matrix": cm,
        "classification_report": rep,
    }
    return metrics


def compare_models(X_train, X_test, y_train, y_test):
    """Train multiple classifiers and return comparison."""
    candidates = {
        "Random Forest"        : RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
        "Gradient Boosting"    : GradientBoostingClassifier(n_estimators=100, random_state=42),
        "Logistic Regression"  : LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "SVM (RBF)"            : SVC(kernel="rbf", probability=True, random_state=42, class_weight="balanced"),
    }
    results = {}
    for name, clf in candidates.items():
        try:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            results[name] = {
                "accuracy" : round(accuracy_score(y_test, y_pred), 4),
                "f1"       : round(f1_score(y_test, y_pred, zero_division=0), 4),
                "recall"   : round(recall_score(y_test, y_pred, zero_division=0), 4),
            }
        except Exception as e:
            results[name] = {"error": str(e)}
    return results


# ─────────────────────────────────────────────
# 4.  Save artefacts
# ─────────────────────────────────────────────

def save_confusion_matrix_plot(cm, classes, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  Confusion matrix saved → {path}")


def save_roc_curve(clf, X_test, y_test, path):
    try:
        y_prob = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
        ax.plot([0,1],[0,1], "k--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        plt.close(fig)
        print(f"  ROC curve saved → {path}")
    except Exception:
        pass


# ─────────────────────────────────────────────
# 5.  Main
# ─────────────────────────────────────────────

def main():
    print("\n🚀  Fall Detection – Model Training")
    print("=" * 50)

    # ── Sensor data ──────────────────────────
    print("\n[1/3] Loading sensor data …")
    sensor_df = load_sensor_data()
    print(f"      {len(sensor_df)} rows | classes: {sensor_df['State'].value_counts().to_dict()}")

    X_s, y_s, sensor_features = build_sensor_dataset(sensor_df)

    # Augment minority class (fall = 1) with slight noise if very imbalanced
    unique, counts = np.unique(y_s, return_counts=True)
    class_counts = dict(zip(unique.tolist(), counts.tolist()))
    if 1 in class_counts and 0 in class_counts:
        ratio = class_counts[0] / max(class_counts.get(1, 1), 1)
        if ratio > 5:
            fall_idx = np.where(y_s == 1)[0]
            augmented = X_s[fall_idx] + np.random.normal(0, 0.01, (len(fall_idx), X_s.shape[1]))
            X_s = np.vstack([X_s, augmented])
            y_s = np.concatenate([y_s, np.ones(len(fall_idx), dtype=y_s.dtype)])
            print(f"      Data augmented: added {len(fall_idx)} synthetic fall samples")

    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X_s, y_s, test_size=0.2, random_state=42, stratify=y_s
    )

    scaler = StandardScaler()
    X_train_s_sc = scaler.fit_transform(X_train_s)
    X_test_s_sc  = scaler.transform(X_test_s)

    rf = RandomForestClassifier(n_estimators=300, max_depth=15,
                                random_state=42, class_weight="balanced",
                                n_jobs=-1)

    print("\n[2/3] Training Random Forest on sensor data …")
    sensor_metrics = evaluate_model(
        rf, X_train_s_sc, X_test_s_sc, y_train_s, y_test_s,
        sensor_features, label="Sensor-based Fall Detection"
    )

    # Feature importance
    feat_imp = {f: round(float(v), 6)
                for f, v in zip(sensor_features, rf.feature_importances_)}
    feat_imp_sorted = dict(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True))

    # Model comparison
    print("\n  Model comparison (sensor data):")
    comparison = compare_models(X_train_s_sc, X_test_s_sc, y_train_s, y_test_s)
    for model_name, res in comparison.items():
        print(f"    {model_name:25s} → {res}")

    # ── Vision / URFall data ─────────────────
    vision_metrics = None
    urfall_df = load_urfall_data()
    if urfall_df is not None:
        print("\n[3/3] Training on URFall vision features …")
        print(f"      {len(urfall_df)} rows | classes: {urfall_df['fall_label'].value_counts().to_dict()}")
        X_v, y_v, vision_features = build_vision_dataset(urfall_df)
        X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(
            X_v, y_v, test_size=0.2, random_state=42, stratify=y_v
        )
        scaler_v = StandardScaler()
        rf_v = RandomForestClassifier(n_estimators=200, random_state=42,
                                      class_weight="balanced", n_jobs=-1)
        pipeline_v = Pipeline([("scaler", scaler_v), ("clf", rf_v)])
        pipeline_v.fit(X_train_v, y_train_v)
        y_pred_v = pipeline_v.predict(X_test_v)

        vision_metrics = {
            "label"     : "Vision-based (URFall)",
            "accuracy"  : round(accuracy_score(y_test_v, y_pred_v), 4),
            "precision" : round(precision_score(y_test_v, y_pred_v, zero_division=0), 4),
            "recall"    : round(recall_score(y_test_v, y_pred_v, zero_division=0), 4),
            "f1_score"  : round(f1_score(y_test_v, y_pred_v, zero_division=0), 4),
            "confusion_matrix": confusion_matrix(y_test_v, y_pred_v).tolist(),
        }
        print(f"      Vision F1: {vision_metrics['f1_score']}")

        # Save vision pipeline too
        joblib.dump(pipeline_v, os.path.join(MODEL_DIR, "fall_detector_vision.pkl"))
        print(f"  Vision model saved.")
    else:
        print("[3/3] URFall data not found – skipping vision model.")

    # ── Save primary model (sensor) ──────────
    primary_pipeline = Pipeline([("scaler", StandardScaler()), ("clf", rf)])
    primary_pipeline.fit(X_s, y_s)   # retrain on full dataset
    model_path = os.path.join(MODEL_DIR, "fall_detector.pkl")
    joblib.dump(primary_pipeline, model_path)
    print(f"\n  Primary model saved → {model_path}")

    # Save scaler separately for dashboard convenience
    final_scaler = primary_pipeline.named_steps["scaler"]
    joblib.dump(final_scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    # Save feature names
    with open(os.path.join(MODEL_DIR, "feature_names.json"), "w") as f:
        json.dump(sensor_features, f, indent=2)

    # Save metrics
    all_metrics = {
        "sensor_model"  : sensor_metrics,
        "vision_model"  : vision_metrics,
        "model_comparison": comparison,
        "training_info" : {
            "total_samples"   : int(len(X_s)),
            "train_samples"   : int(len(X_train_s)),
            "test_samples"    : int(len(X_test_s)),
            "features"        : len(sensor_features),
            "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
        }
    }
    metrics_path = os.path.join(MODEL_DIR, "model_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  Metrics saved     → {metrics_path}")

    # Save feature importance
    fi_path = os.path.join(MODEL_DIR, "feature_importance.json")
    with open(fi_path, "w") as f:
        json.dump(feat_imp_sorted, f, indent=2)
    print(f"  Feature importance→ {fi_path}")

    # Save plots
    save_confusion_matrix_plot(
        np.array(sensor_metrics["confusion_matrix"]),
        classes=["Normal","Fall"],
        path=os.path.join(MODEL_DIR, "confusion_matrix.png")
    )
    save_roc_curve(rf, X_test_s_sc, y_test_s,
                   path=os.path.join(MODEL_DIR, "roc_curve.png"))

    # Save model comparison chart
    fig, ax = plt.subplots(figsize=(8, 4))
    model_names = list(comparison.keys())
    f1_vals = [comparison[m].get("f1", 0) for m in model_names]
    acc_vals = [comparison[m].get("accuracy", 0) for m in model_names]
    x = np.arange(len(model_names))
    ax.bar(x - 0.2, f1_vals, 0.4, label="F1 Score", color="#4C72B0")
    ax.bar(x + 0.2, acc_vals, 0.4, label="Accuracy", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(MODEL_DIR, "model_comparison.png"), dpi=100)
    plt.close(fig)
    print(f"  Model comparison chart saved.")

    print("\n✅  Training complete!")
    print(f"   Primary model: Sensor-based RF")
    print(f"   Accuracy : {sensor_metrics['accuracy']}")
    print(f"   F1 Score : {sensor_metrics['f1_score']}")
    print(f"   ROC AUC  : {sensor_metrics['roc_auc']}")


if __name__ == "__main__":
    main()
