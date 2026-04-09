"""
cluster.py — KMeans Usage Pattern Clustering
Automated Energy Concierge | ML Final Project
Groups hours into: peak-heavy, off-peak, solar, weekend-light
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

FEATURES = ["total_watts", "electricity_rate_inr", "hour",
            "is_weekend", "temperature_c", "solar_irradiance_wm2",
            "cost_inr", "total_kwh"]

CLUSTER_NAMES = {0: "Off-Peak Night", 1: "Peak Morning",
                 2: "Solar Afternoon", 3: "Evening Load"}

def train(mode="household"):
    print(f"\nKMeans Clustering — {mode} mode")
    df = pd.read_csv(f"data/{mode}_energy.csv", parse_dates=["timestamp"])

    X = df[FEATURES].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Find best K via silhouette
    best_k, best_score = 4, -1
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        if score > best_score:
            best_score, best_k = score, k
    print(f"  Best K = {best_k}  (silhouette = {best_score:.4f})")

    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(X_scaled)
# Cluster profiles
    print("\nCluster profiles:")
    profile = df.groupby("cluster").agg(
        avg_watts=("total_watts", "mean"),
        avg_rate=("electricity_rate_inr", "mean"),
        avg_cost=("cost_inr", "mean"),
        avg_hour=("hour", "mean"),
    ).round(2)

    for cid, row in profile.iterrows():
        label = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        print(f"\n  [{cid}] {label}")
        print(f"    Avg watts  : {row['avg_watts']:.0f} W")
        print(f"    Avg rate   : Rs {row['avg_rate']:.2f}/kWh")
        print(f"    Avg cost   : Rs {row['avg_cost']:.2f}/hr")
        print(f"    Peak hour  : {row['avg_hour']:.0f}:00")

    # Plot: hour vs watts, colored by cluster
    plt.figure(figsize=(12, 5))
    scatter = plt.scatter(df["hour"], df["total_watts"],
                          c=df["cluster"], cmap="tab10", alpha=0.5, s=15)
    plt.colorbar(scatter, label="Cluster")
    plt.title(f"KMeans Usage Clusters — {mode}")
    plt.xlabel("Hour of Day"); plt.ylabel("Total Watts")
    plt.tight_layout()
    plt.savefig(f"plots/clusters_{mode}.png", dpi=150)
    plt.close()

    # Cost by cluster
    cost_by_cluster = df.groupby("cluster")["cost_inr"].sum().sort_values(ascending=False)
    cost_by_cluster.plot(kind="bar", color="#0F6E56", figsize=(7,4))
    plt.title(f"Total Cost by Usage Cluster — {mode}")
    plt.xlabel("Cluster"); plt.ylabel("Total Cost (Rs)")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(f"plots/cluster_cost_{mode}.png", dpi=150)
    plt.close()

    joblib.dump(km,     f"models/kmeans_{mode}.pkl")
    joblib.dump(scaler, f"models/kmeans_scaler_{mode}.pkl")
    df.to_csv(f"data/{mode}_clustered.csv", index=False)
    print(f"\n  Model saved : models/kmeans_{mode}.pkl")
    print(f"  Data saved  : data/{mode}_clustered.csv")

if __name__ == "__main__":
    for mode in ["household", "workspace"]:
        train(mode)
    print("\nDone! Run: python regression.py")