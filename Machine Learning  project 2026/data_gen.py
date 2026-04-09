"""
data_gen.py — Synthetic Energy Data Generator
Automated Energy Concierge | ML Final Project
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

SEED = 42
np.random.seed(SEED)
DAYS = 30
START_DATE = datetime(2026, 1, 1)

WORKSPACE_DEVICES = {
    "3d_printer":     {"base_watts": 120,  "spike": 0.1,  "hours": [8, 20], "type": "continuous"},
    "ceramic_kiln":   {"base_watts": 4800, "spike": 0.05, "hours": [6, 22], "type": "burst"},
    "power_saw":      {"base_watts": 1800, "spike": 0.8,  "hours": [9, 17], "type": "spike"},
    "air_compressor": {"base_watts": 900,  "spike": 0.4,  "hours": [9, 18], "type": "spike"},
    "led_lighting":   {"base_watts": 80,   "spike": 0.0,  "hours": [7, 22], "type": "continuous"},
    "laptop":         {"base_watts": 65,   "spike": 0.1,  "hours": [8, 20], "type": "continuous"},
}

HOUSEHOLD_DEVICES = {
    "ac":              {"base_watts": 1500, "spike": 0.2,  "hours": [12, 23], "type": "continuous"},
    "washing_machine": {"base_watts": 500,  "spike": 0.3,  "hours": [7, 21],  "type": "burst"},
    "water_heater":    {"base_watts": 2000, "spike": 0.1,  "hours": [5, 9],   "type": "burst"},
    "refrigerator":    {"base_watts": 150,  "spike": 0.05, "hours": [0, 24],  "type": "continuous"},
    "ev_charger":      {"base_watts": 3300, "spike": 0.0,  "hours": [21, 24], "type": "continuous"},
    "microwave":       {"base_watts": 1000, "spike": 0.9,  "hours": [7, 21],  "type": "spike"},
    "lighting":        {"base_watts": 200,  "spike": 0.0,  "hours": [18, 23], "type": "continuous"},
    "tv":              {"base_watts": 120,  "spike": 0.0,  "hours": [18, 23], "type": "continuous"},
}

def get_electricity_rate(hour, dow):
    base = 5.5
    if dow >= 5:
        rate = base * 0.8
    elif 8 <= hour <= 11 or 18 <= hour <= 22:
        rate = base * 1.6
    elif 0 <= hour <= 5:
        rate = base * 0.5
    elif 12 <= hour <= 16:
        rate = base * 0.85
    else:
        rate = base
    return max(round(rate + np.random.normal(0, 0.15), 2), 2.0)

def get_weather(hour, day_idx):
    temp = 28 + 6*np.sin((day_idx/30)*np.pi) - 5*np.cos((hour/24)*2*np.pi) + np.random.normal(0,1.2)
    wind = max(0, np.random.normal(12,5) + (4 if hour<=6 else 0))
    solar = max(0, 800*np.sin(np.pi*(hour-6)/12) + np.random.normal(0,30)) if 6<=hour<=18 else 0
    humidity = float(np.clip(60+20*np.sin((hour/24)*2*np.pi)+np.random.normal(0,5),30,100))
    return round(temp,1), round(wind,1), round(solar,1), round(humidity,1)

def device_consumption(info, hour):
    h_start, h_end = info["hours"]
    base = info["base_watts"]
    if not (h_start <= hour < h_end):
        return round(base * 0.01, 2)
    if info["type"] == "continuous":
        return round(max(0, base + np.random.normal(0, base*0.05)), 2)
    elif info["type"] == "spike":
        return round(base*np.random.uniform(0.8,1.2),2) if np.random.random()<info["spike"] else round(base*0.05,2)
    elif info["type"] == "burst":
        return round(base*np.random.uniform(0.85,1.0),2) if np.random.random()<info["spike"]*0.3 else round(base*0.02,2)
    return 0.0

def inject_anomaly(row, p=0.02):
    if np.random.random() < p:
        kind = np.random.choice(["device_left_on","power_surge","phantom_load"])
        if kind=="device_left_on": row["total_watts"] *= np.random.uniform(1.4,2.0)
        elif kind=="power_surge":  row["total_watts"] *= np.random.uniform(1.8,3.0)
        else:                      row["total_watts"] += np.random.uniform(200,600)
        row["anomaly"], row["anomaly_type"] = 1, kind
    else:
        row["anomaly"], row["anomaly_type"] = 0, "normal"
    return row

def generate_data(mode="household"):
    devices = HOUSEHOLD_DEVICES if mode=="household" else WORKSPACE_DEVICES
    records = []
    for day_idx in range(DAYS):
        date = START_DATE + timedelta(days=day_idx)
        dow = date.weekday()
        for hour in range(24):
            ts = date + timedelta(hours=hour)
            rate = get_electricity_rate(hour, dow)
            temp, wind, solar, humidity = get_weather(hour, day_idx)
            d_watts = {dev: device_consumption(info, hour) for dev, info in devices.items()}
            total_w = sum(d_watts.values())
            row = {
                "timestamp": ts, "date": date.date(), "hour": hour,
                "day_of_week": dow, "is_weekend": int(dow>=5), "mode": mode,
                "electricity_rate_inr": rate, "temperature_c": temp,
                "wind_speed_kmh": wind, "solar_irradiance_wm2": solar,
                "humidity_pct": humidity, "total_watts": round(total_w,2),
                "total_kwh": round(total_w/1000,4),
                "cost_inr": round((total_w/1000)*rate,2),
                **{f"{k}_watts": v for k,v in d_watts.items()},
            }
            records.append(inject_anomaly(row))
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for mode in ["household", "workspace"]:
        df = generate_data(mode=mode)
        df.to_csv(f"data/{mode}_energy.csv", index=False)
        print(f"{mode}: {len(df)} rows | Rs {df['cost_inr'].sum():.2f}/month | {df['anomaly'].sum()} anomalies")
    print("Done! Run: python lstm_model.py")