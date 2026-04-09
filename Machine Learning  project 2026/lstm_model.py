"""
lstm_model.py — LSTM Time-Series Price Forecaster
Automated Energy Concierge | ML Final Project
Input : Past 24hrs of electricity rate + weather features
Output: Next 24hr electricity rate forecast
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ─── CONFIG ───────────────────────────────────────────────────────────────────
LOOKBACK    = 24   # use last 24 hours to predict next hour
FORECAST    = 24   # predict next 24 hours
EPOCHS      = 50
BATCH_SIZE  = 32
TEST_SPLIT  = 0.2
FEATURES    = ["electricity_rate_inr", "temperature_c",
               "wind_speed_kmh", "solar_irradiance_wm2",
               "humidity_pct", "hour", "day_of_week", "is_weekend"]

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
def load_and_prepare(mode="household"):
    df = pd.read_csv(f"data/{mode}_energy.csv", parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

# ─── SEQUENCE BUILDER ─────────────────────────────────────────────────────────
def create_sequences(data, lookback=LOOKBACK):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i, 0])          # predict electricity_rate_inr (col 0)
    return np.array(X), np.array(y)

# ─── BUILD MODEL ──────────────────────────────────────────────────────────────
def build_lstm(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

# ─── TRAIN ────────────────────────────────────────────────────────────────────
def train(mode="household"):
    print(f"\nTraining LSTM — {mode} mode")
    df = load_and_prepare(mode)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[FEATURES])

    X, y = create_sequences(scaled)
    split = int(len(X) * (1 - TEST_SPLIT))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = build_lstm((X_train.shape[1], X_train.shape[2]))
    model.summary()

    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_split=0.1, callbacks=[es], verbose=1
    )

    # ─── EVALUATE ─────────────────────────────────────────────────────────────
    y_pred_scaled = model.predict(X_test).flatten()

    # Inverse transform (only rate column)
    dummy = np.zeros((len(y_pred_scaled), len(FEATURES)))
    dummy[:, 0] = y_pred_scaled
    y_pred = scaler.inverse_transform(dummy)[:, 0]

    dummy2 = np.zeros((len(y_test), len(FEATURES)))
    dummy2[:, 0] = y_test
    y_true = scaler.inverse_transform(dummy2)[:, 0]

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    print(f"\nResults ({mode}):")
    print(f"  MAE  : {mae:.4f} Rs/kWh")
    print(f"  RMSE : {rmse:.4f} Rs/kWh")
    print(f"  R2   : {r2:.4f}")

    # ─── SAVE ─────────────────────────────────────────────────────────────────
    model.save(f"models/lstm_{mode}.h5")
    joblib.dump(scaler, f"models/lstm_scaler_{mode}.pkl")
    print(f"  Model saved: models/lstm_{mode}.h5")

    # ─── PLOT ─────────────────────────────────────────────────────────────────
    plt.figure(figsize=(12, 4))
    plt.plot(y_true[:72],  label="Actual Rate",    linewidth=2)
    plt.plot(y_pred[:72],  label="Predicted Rate", linewidth=2, linestyle="--")
    plt.title(f"LSTM — 24hr Electricity Rate Forecast ({mode})")
    plt.xlabel("Hours")
    plt.ylabel("Rs/kWh")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"plots/lstm_{mode}.png", dpi=150)
    plt.close()
    print(f"  Plot saved : plots/lstm_{mode}.png")

    # ─── 24HR FORECAST (last window) ──────────────────────────────────────────
    last_window = scaled[-LOOKBACK:]
    forecast_scaled = []
    current = last_window.copy()

    for _ in range(FORECAST):
        pred = model.predict(current[np.newaxis, :, :], verbose=0)[0, 0]
        forecast_scaled.append(pred)
        new_row = current[-1].copy()
        new_row[0] = pred
        current = np.vstack([current[1:], new_row])

    dummy3 = np.zeros((FORECAST, len(FEATURES)))
    dummy3[:, 0] = forecast_scaled
    forecast_rates = scaler.inverse_transform(dummy3)[:, 0]

    print(f"\n  24-hour Rate Forecast (Rs/kWh):")
    for h, rate in enumerate(forecast_rates):
        tag = "PEAK      🔴" if rate > 7.5 else ("CHEAP 🟢" if rate < 3.5 else "MID   🟡")
        print(f"    Hour {h:02d}:00 → Rs {rate:.2f}  {tag}")

    cheapest = np.argmin(forecast_rates)
    print(f"\n  Best hour to run heavy appliances: {cheapest:02d}:00")
    print(f"  Cheapest rate: Rs {forecast_rates[cheapest]:.2f}/kWh")

    return model, scaler, forecast_rates

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for mode in ["household", "workspace"]:
        train(mode)
    print("\nDone! Run: python rf_model.py")