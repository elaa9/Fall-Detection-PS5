"""
Fall Detection – Model Usage Examples
======================================
Shows three ways to use the trained model:

  1. Single prediction  (one reading)
  2. Sequence prediction (list of readings, with rolling context)
  3. CSV file prediction (batch from file)

Run:
    python predict.py
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

# ── Load artefacts ──────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

MODEL_PATH   = os.path.join(MODEL_DIR, "fall_detector.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "feature_names.json")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run  python train_model.py  first."
    )

model    = joblib.load(MODEL_PATH)
features = json.load(open(FEATURE_PATH))
N_FEAT   = len(features)   # 12


# ── Feature engineering (mirrors train_model.py) ───────────────────────────

def build_features_from_sequence(acc_list: list, gyro_list: list) -> np.ndarray:
    """
    Build the full 12-feature matrix from parallel lists of
    Acceleration and AngularVelocity values.

    Parameters
    ----------
    acc_list  : list[float]  – acceleration readings (mg)
    gyro_list : list[float]  – angular velocity readings (mdps)

    Returns
    -------
    np.ndarray of shape (n_samples, 12)
    """
    df = pd.DataFrame({"Acceleration": acc_list, "AngularVelocity": gyro_list})

    df["acc_magnitude"]  = df["Acceleration"].abs()
    df["gyro_magnitude"] = df["AngularVelocity"].abs()
    df["acc_gyro_ratio"] = df["Acceleration"] / df["AngularVelocity"].replace(0, 1e-9)
    df["combined_mag"]   = np.sqrt(df["Acceleration"]**2 + df["AngularVelocity"]**2)

    df["acc_rolling_mean"]  = df["Acceleration"].rolling(3, min_periods=1).mean()
    df["acc_rolling_std"]   = df["Acceleration"].rolling(3, min_periods=1).std().fillna(0)
    df["gyro_rolling_mean"] = df["AngularVelocity"].rolling(3, min_periods=1).mean()
    df["gyro_rolling_std"]  = df["AngularVelocity"].rolling(3, min_periods=1).std().fillna(0)

    df["acc_diff"]  = df["Acceleration"].diff().fillna(0)
    df["gyro_diff"] = df["AngularVelocity"].diff().fillna(0)

    return df[features].values


def build_features_single(acc: float, gyro: float) -> np.ndarray:
    """Convenience wrapper for a single reading (no rolling context)."""
    return build_features_from_sequence([acc], [gyro])


# ── Core predict function ───────────────────────────────────────────────────

def predict(acc, gyro):
    """
    Predict fall / normal for one or many readings.

    Parameters
    ----------
    acc  : float or list[float]
    gyro : float or list[float]

    Returns
    -------
    dict with keys:
      prediction  – 0 (Normal) or 1 (Fall)  [or list if multiple]
      probability – fall probability 0–1     [or list if multiple]
      label       – "Normal" or "Fall"       [or list if multiple]
    """
    is_scalar = isinstance(acc, (int, float))

    if is_scalar:
        X = build_features_single(float(acc), float(gyro))
    else:
        X = build_features_from_sequence(list(acc), list(gyro))

    preds = model.predict(X)
    try:
        probs = model.predict_proba(X)[:, 1]
    except Exception:
        probs = preds.astype(float)

    labels = ["Fall" if p == 1 else "Normal" for p in preds]

    if is_scalar:
        return {
            "prediction" : int(preds[0]),
            "probability": round(float(probs[0]), 4),
            "label"      : labels[0],
        }
    return {
        "prediction" : preds.tolist(),
        "probability": [round(float(p), 4) for p in probs],
        "label"      : labels,
    }


def predict_csv(csv_path: str, output_path: str = None) -> pd.DataFrame:
    """
    Run predictions on a CSV file.

    The CSV must contain at minimum:
      - Acceleration
      - AngularVelocity

    Saves results to output_path (defaults to <input>_predictions.csv).

    Returns the annotated DataFrame.
    """
    df = pd.read_csv(csv_path)
    if "Acceleration" not in df.columns or "AngularVelocity" not in df.columns:
        raise ValueError("CSV must have 'Acceleration' and 'AngularVelocity' columns.")

    result = predict(df["Acceleration"].tolist(), df["AngularVelocity"].tolist())

    df["Prediction"]   = result["prediction"]
    df["Fall_Prob"]    = result["probability"]
    df["Predicted_Class"] = result["label"]

    if output_path is None:
        base, ext = os.path.splitext(csv_path)
        output_path = base + "_predictions.csv"

    df.to_csv(output_path, index=False)
    print(f"  Predictions saved → {output_path}")
    return df


# ════════════════════════════════════════════════════════════════════════════
#  Demo
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "="*55)
    print("  Fall Detection – Model Usage Demo")
    print("="*55)

    # ── Example 1: single normal reading ──────────────────
    print("\n[Example 1] Single reading – Normal activity")
    result = predict(acc=3500.0, gyro=4000.0)
    print(f"  Acceleration   : 3500.0 mg")
    print(f"  Angular Velocity: 4000.0 mdps")
    print(f"  → Prediction   : {result['label']}  (prob={result['probability']})")

    # ── Example 2: single fall reading ────────────────────
    print("\n[Example 2] Single reading – Fall event")
    result = predict(acc=12000.0, gyro=25000.0)
    print(f"  Acceleration   : 12000.0 mg")
    print(f"  Angular Velocity: 25000.0 mdps")
    print(f"  → Prediction   : {result['label']}  (prob={result['probability']})")

    # ── Example 3: sequence (list of readings) ─────────────
    print("\n[Example 3] Sequence prediction (5 readings)")
    acc_seq  = [2500, 2800, 11500, 14000, 3200]
    gyro_seq = [3100, 3500, 22000, 28000, 4000]
    result = predict(acc=acc_seq, gyro=gyro_seq)
    print(f"  {'#':<4} {'Acc':>8} {'Gyro':>8}  {'Label':<8}  {'Fall Prob':>10}")
    print(f"  {'-'*46}")
    for i, (acc_v, gyro_v, lbl, prob) in enumerate(zip(
        acc_seq, gyro_seq, result["label"], result["probability"]
    )):
        marker = " ← 🚨 FALL" if lbl == "Fall" else ""
        print(f"  {i+1:<4} {acc_v:>8.0f} {gyro_v:>8.0f}  {lbl:<8}  {prob:>10.4f}{marker}")

    # ── Example 4: CSV batch prediction ───────────────────
    print("\n[Example 4] Batch CSV prediction")
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    sample_csv = os.path.join(data_dir, "Data_0.csv")
    if os.path.exists(sample_csv):
        df_result = predict_csv(sample_csv)
        n_falls  = int((df_result["Prediction"] == 1).sum())
        n_normal = int((df_result["Prediction"] == 0).sum())
        print(f"  File     : Data_0.csv  ({len(df_result)} rows)")
        print(f"  Falls    : {n_falls}")
        print(f"  Normal   : {n_normal}")
        print(f"  Avg fall prob: {df_result['Fall_Prob'].mean():.4f}")
        print(f"\n  First 5 predictions:")
        print(df_result[["Time","Acceleration","AngularVelocity",
                          "Prediction","Fall_Prob","Predicted_Class"]].head().to_string(index=False))
    else:
        print("  (Data_0.csv not found – skipping CSV demo)")

    print("\n" + "="*55)
    print("  Done. Import predict() in your own code:")
    print()
    print("    from predict import predict")
    print("    result = predict(acc=5000, gyro=8000)")
    print("    print(result['label'], result['probability'])")
    print("="*55 + "\n")
