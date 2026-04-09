"""
anomaly.py — Isolation Forest Anomaly Detector
Automated Energy Concierge | ML Final Project
Detects: device left on, power surges, phantom loads
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

FEATURES = ["total_watts", "total_kwh", "cost_inr",
            "electricity_rate_inr", "hour", "is_weekend",
            "watt_diff", "watt_rolling_mean_3h", "watt_rolling_std_3h"]

def engineer(df):
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["watt_diff"]            = df["total_watts"].diff().fillna(0)
    df["watt_rolling_mean_3h"] = df["total_watts"].rolling(3, min_periods=1).mean()
    df["watt_rolling_std_3h"]  = df["total_watts"].rolling(3, min_periods=1).std().fillna(0)
    return df

def train(mode="household"):
    print(f"\nTraining Isolation Forest — {mode} mode")
    df = pd.read_csv(f"data/{mode}_energy.csv", parse_dates=["timestamp"])
    df = engineer(df)

    X = df[FEATURES].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    contamination = df["anomaly"].mean()
    iso = IsolationForest(n_estimators=200, contamination=contamination,
                          random_state=42, n_jobs=-1)
    iso.fit(X_scaled)

    df["anomaly_score"] = iso.decision_function(X_scaled)
    df["predicted_anomaly"] = (iso.predict(X_scaled) == -1).astype(int)

    # Evaluate against injected labels
    print("\nEvaluation vs injected anomaly labels:")
    print(classification_report(df["anomaly"], df["predicted_anomaly"],
          target_names=["Normal", "Anomaly"], zero_division=0))

    detected = df[df["predicted_anomaly"] == 1]
    print(f"Total anomalies detected : {len(detected)}")
    print(f"True anomalies in data   : {df['anomaly'].sum()}")

    # Plot anomaly scores
    plt.figure(figsize=(14, 4))
    plt.plot(df["total_watts"], label="Total Watts", alpha=0.6)
    anom_idx = df[df["predicted_anomaly"] == 1].index
    plt.scatter(anom_idx, df.loc[anom_idx, "total_watts"],
                color="red", label="Detected Anomaly", zorder=5, s=30)
    plt.title(f"Isolation Forest — Anomaly Detection ({mode})")
    plt.xlabel("Hour Index"); plt.ylabel("Watts")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"plots/anomaly_{mode}.png", dpi=150)
    plt.close()

    # Anomaly type breakdown
    if "anomaly_type" in df.columns:
        print("\nDetected anomaly breakdown:")
        caught = df[df["predicted_anomaly"] == 1]["anomaly_type"].value_counts()
        for kind, count in caught.items():
            print(f"  {kind:<20} : {count}")

    joblib.dump(iso,    f"models/iso_{mode}.pkl")
    joblib.dump(scaler, f"models/iso_scaler_{mode}.pkl")
    print(f"\n  Model saved: models/iso_{mode}.pkl")
    print(f"  Plot saved : plots/anomaly_{mode}.png")

if __name__ == "__main__":
    for mode in ["household", "workspace"]:
        train(mode)
    print("\nDone! Run: python cluster.py")