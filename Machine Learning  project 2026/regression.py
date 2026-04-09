"""
regression.py — Linear Regression Bill Predictor
Automated Energy Concierge | ML Final Project
Predicts next day's total energy cost + monthly trend
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, os
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

FEATURES = ["hour", "day_of_week", "is_weekend", "temperature_c",
            "wind_speed_kmh", "solar_irradiance_wm2", "humidity_pct",
            "electricity_rate_inr", "total_kwh"]

def train(mode="household"):
    print(f"\nLinear Regression — {mode} mode")
    df = pd.read_csv(f"data/{mode}_energy.csv", parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Daily aggregation for trend prediction
    daily = df.groupby("date").agg(
        total_cost=("cost_inr", "sum"),
        avg_temp=("temperature_c", "mean"),
        avg_rate=("electricity_rate_inr", "mean"),
        total_kwh=("total_kwh", "sum"),
        peak_hours=("hour", lambda x: ((x >= 8) & (x <= 22)).sum()),
    ).reset_index()
    daily["day_num"] = range(len(daily))
    daily["is_weekend"] = pd.to_datetime(daily["date"]).dt.dayofweek.apply(lambda d: int(d>=5))

    # ─── Hourly cost prediction ────────────────────────────────────────────────
    X_h = df[FEATURES].fillna(0)
    y_h = df["cost_inr"]
    scaler = StandardScaler()
    X_h_s = scaler.fit_transform(X_h)

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_h_poly = poly.fit_transform(X_h_s)

    X_train, X_test, y_train, y_test = train_test_split(
        X_h_poly, y_h, test_size=0.2, random_state=42)
    reg = Ridge(alpha=1.0)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    print(f"  Hourly cost prediction:")
    print(f"    MAE  : Rs {mae:.4f}")
    print(f"    RMSE : Rs {rmse:.4f}")
    print(f"    R2   : {r2:.4f}")

    # ─── Daily trend line ──────────────────────────────────────────────────────
    X_d = daily[["day_num","avg_temp","avg_rate","total_kwh","is_weekend"]].values
    y_d = daily["total_cost"].values
    lr  = LinearRegression()
    lr.fit(X_d, y_d)
    y_d_pred = lr.predict(X_d)
    daily_r2 = r2_score(y_d, y_d_pred)
    print(f"\n  Daily bill trend R2: {daily_r2:.4f}")

    # Forecast next 7 days
    last_day = daily.iloc[-1]
    future = []
    for i in range(1, 8):
        row = [last_day["day_num"] + i, last_day["avg_temp"],
               last_day["avg_rate"], last_day["total_kwh"],
               1 if (i % 7) >= 5 else 0]
        future.append(row)
    future_pred = lr.predict(np.array(future))
    print(f"\n  7-day cost forecast (Rs/day):")
    for i, cost in enumerate(future_pred, 1):
        print(f"    Day +{i}: Rs {cost:.2f}")

    # Plot trend
    plt.figure(figsize=(12, 5))
    plt.plot(daily["day_num"], daily["total_cost"], label="Actual Daily Cost", linewidth=2)
    plt.plot(daily["day_num"], y_d_pred, label="Trend Line", linestyle="--", linewidth=2)
    plt.scatter(range(len(daily), len(daily)+7), future_pred,
                color="red", label="7-day Forecast", zorder=5)
    plt.title(f"Daily Energy Cost Trend & Forecast — {mode}")
    plt.xlabel("Day"); plt.ylabel("Cost (Rs)")
    plt.legend(); plt.tight_layout()
    plt.savefig(f"plots/regression_{mode}.png", dpi=150)
    plt.close()

    # Monthly bill breakdown pie
    dev_cols = [c for c in df.columns if c.endswith("_watts") and c != "total_watts"]
    avg_rate = df["electricity_rate_inr"].mean()
    dev_costs = {c.replace("_watts",""):
                 round((df[c]/1000).sum() * avg_rate, 2) for c in dev_cols}
    plt.figure(figsize=(7,7))
    plt.pie(list(dev_costs.values()), labels=list(dev_costs.keys()),
            autopct="%1.1f%%", startangle=140)
    plt.title(f"Monthly Bill Breakdown by Device — {mode}")
    plt.tight_layout()
    plt.savefig(f"plots/bill_pie_{mode}.png", dpi=150)
    plt.close()

    joblib.dump(reg,    f"models/reg_{mode}.pkl")
    joblib.dump(scaler, f"models/reg_scaler_{mode}.pkl")
    joblib.dump(poly,   f"models/reg_poly_{mode}.pkl")
    joblib.dump(lr,     f"models/reg_trend_{mode}.pkl")
    print(f"\n  Models saved: models/reg_{mode}.pkl")
    print(f"  Plots saved : plots/regression_{mode}.png")
    print(f"               plots/bill_pie_{mode}.png")

if __name__ == "__main__":
    for mode in ["household", "workspace"]:
        train(mode)
    print("\nDone! Run: python rl_agent.py")