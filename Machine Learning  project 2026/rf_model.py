"""
rf_model.py — Random Forest Device Profiler
Automated Energy Concierge | ML Final Project
Identifies device energy signatures + finds the biggest bill offender
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

FEATURES = ["total_watts", "total_kwh", "electricity_rate_inr",
            "temperature_c", "hour", "day_of_week", "is_weekend",
            "solar_irradiance_wm2", "wind_speed_kmh"]

# ─── LOAD & LABEL ─────────────────────────────────────────────────────────────
def load_and_label(mode="household"):
    df = pd.read_csv(f"data/{mode}_energy.csv", parse_dates=["timestamp"])

    # Get device watt columns
    dev_cols = [c for c in df.columns if c.endswith("_watts")
                and c != "total_watts"]

    # Label = device drawing the MOST power at that hour
    df["dominant_device"] = df[dev_cols].idxmax(axis=1).str.replace("_watts", "")
    return df, dev_cols

# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────
def add_features(df, dev_cols):
    df["watt_rolling_mean_3h"] = df["total_watts"].rolling(3, min_periods=1).mean()
    df["watt_rolling_std_3h"]  = df["total_watts"].rolling(3, min_periods=1).std().fillna(0)
    df["watt_diff"]            = df["total_watts"].diff().fillna(0)
    df["cost_per_kwh_ratio"]   = df["cost_inr"] / (df["total_kwh"] + 1e-5)
    df["peak_hour"]            = df["hour"].apply(lambda h: 1 if (8<=h<=11 or 18<=h<=22) else 0)

    # Device-level percentage contribution
    for col in dev_cols:
        df[f"{col}_pct"] = df[col] / (df["total_watts"] + 1e-5)

    return df

# ─── TRAIN ────────────────────────────────────────────────────────────────────
def train(mode="household"):
    print(f"\nTraining Random Forest — {mode} mode")
    df, dev_cols = load_and_label(mode)
    df = add_features(df, dev_cols)

    feature_cols = (FEATURES +
                    ["watt_rolling_mean_3h", "watt_rolling_std_3h",
                     "watt_diff", "cost_per_kwh_ratio", "peak_hour"] +
                    [f"{c}_pct" for c in dev_cols])

    X = df[feature_cols].fillna(0)
    le = LabelEncoder()
    y = le.fit_transform(df["dominant_device"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # ─── EVALUATE ─────────────────────────────────────────────────────────────
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
          target_names=le.classes_, zero_division=0))

    # ─── CONFUSION MATRIX ─────────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"RF Confusion Matrix — {mode}")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"plots/rf_confusion_{mode}.png", dpi=150)
    plt.close()

    # ─── FEATURE IMPORTANCE ───────────────────────────────────────────────────
    importances = pd.Series(rf.feature_importances_, index=feature_cols)
    top15 = importances.nlargest(15)

    plt.figure(figsize=(10, 5))
    top15.sort_values().plot(kind="barh", color="#185FA5")
    plt.title(f"Top 15 Feature Importances — RF ({mode})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"plots/rf_importance_{mode}.png", dpi=150)
    plt.close()
    print(f"\nTop 5 features: {list(top15.index[:5])}")

    # ─── BILL OFFENDER ANALYSIS ───────────────────────────────────────────────
    print(f"\nDevice Bill Analysis ({mode}):")
    print("-" * 45)
    df2 = pd.read_csv(f"data/{mode}_energy.csv")
    dev_cols2 = [c for c in df2.columns if c.endswith("_watts") and c != "total_watts"]
    rate = df2["electricity_rate_inr"].mean()
    total_cost = df2["cost_inr"].sum()

    breakdown = {}
    for col in dev_cols2:
        dev_kwh = (df2[col] / 1000).sum()
        dev_cost = dev_kwh * rate
        breakdown[col.replace("_watts","")] = {
            "kwh": round(dev_kwh, 2),
            "cost_inr": round(dev_cost, 2),
            "pct": round(dev_cost / total_cost * 100, 1)
        }

    bdf = pd.DataFrame(breakdown).T.sort_values("pct", ascending=False)
    for dev, row in bdf.iterrows():
        bar = "█" * int(row["pct"] / 2)
        print(f"  {dev:<18} Rs {row['cost_inr']:>7.2f}  {row['pct']:>5.1f}%  {bar}")

    top_offender = bdf.index[0]
    print(f"\n  Biggest offender: {top_offender.upper()}")
    print(f"  It accounts for {bdf.iloc[0]['pct']}% of your monthly bill!")

    # ─── SAVE ─────────────────────────────────────────────────────────────────
    joblib.dump(rf, f"models/rf_{mode}.pkl")
    joblib.dump(le, f"models/rf_encoder_{mode}.pkl")
    joblib.dump(feature_cols, f"models/rf_features_{mode}.pkl")
    print(f"\n  Model saved: models/rf_{mode}.pkl")
    print(f"  Plots saved: plots/rf_confusion_{mode}.png")
    print(f"               plots/rf_importance_{mode}.png")
    return rf, le

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for mode in ["household", "workspace"]:
        train(mode)
    print("\nDone! Run: python anomaly.py")