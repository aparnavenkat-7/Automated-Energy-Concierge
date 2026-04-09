"""
app.py — Streamlit Dashboard
Automated Energy Concierge | ML Final Project
Ties all 6 algorithms into one interactive UI
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib, os, warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Energy Concierge",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #0F6E56, #1D9E75);
    border-radius: 12px; padding: 20px; color: white;
    text-align: center; margin: 4px;
}
.alert-box {
    background: #E1F5EE; border-left: 5px solid #0F6E56;
    padding: 16px; border-radius: 8px; margin: 8px 0;
}
.alert-peak {
    background: #FAECE7; border-left: 5px solid #993C1D;
    padding: 16px; border-radius: 8px; margin: 8px 0;
}
.big-number { font-size: 2.2rem; font-weight: 700; }
.sub-label  { font-size: 0.85rem; opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

# ─── LOAD DATA & MODELS ───────────────────────────────────────────────────────
@st.cache_data
def load_data(mode):
    path = f"data/{mode}_energy.csv"
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["timestamp"])
    return None

@st.cache_resource
def load_models(mode):
    models = {}
    files = {
        "rf":          f"models/rf_{mode}.pkl",
        "rf_enc":      f"models/rf_encoder_{mode}.pkl",
        "iso":         f"models/iso_{mode}.pkl",
        "iso_scaler":  f"models/iso_scaler_{mode}.pkl",
        "kmeans":      f"models/kmeans_{mode}.pkl",
        "reg":         f"models/reg_{mode}.pkl",
        "reg_scaler":  f"models/reg_scaler_{mode}.pkl",
        "reg_poly":    f"models/reg_poly_{mode}.pkl",
        "reg_trend":   f"models/reg_trend_{mode}.pkl",
        "qtable":      f"models/qtable_{mode}.pkl",
        "rl_rates":    f"models/rl_rates_{mode}.pkl",
    }
    for k, p in files.items():
        if os.path.exists(p):
            models[k] = joblib.load(p)
    return models

def price_level(rate):
    if rate < 3.5:  return 0, "🟢 CHEAP",  "#0F6E56"
    elif rate < 7.0: return 1, "🟡 MID",    "#854F0B"
    else:            return 2, "🔴 PEAK",   "#993C1D"

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/lightning-bolt.png", width=64)
    st.title("Energy Concierge")
    st.caption("Automated ML-powered advisor")
    st.divider()

    mode = st.radio("Mode", ["household", "workspace"],
                    format_func=lambda x: "🏠 Household" if x=="household" else "🔧 Workspace")
    st.divider()

    current_hour = st.slider("Simulate Current Hour", 0, 23, 8)
    task_duration = st.slider("Task Duration (hrs)", 1, 12, 6)
    st.divider()
    st.caption("ML Final Project | 2nd Year")
    st.caption("6 Algorithms Pipeline")

# ─── LOAD ─────────────────────────────────────────────────────────────────────
df      = load_data(mode)
models  = load_models(mode)

if df is None:
    st.error("Data not found. Run data_gen.py first.")
    st.stop()

# ─── HEADER ───────────────────────────────────────────────────────────────────
st.title("⚡ Automated Energy Concierge")
st.caption(f"Mode: {'🏠 Household' if mode=='household' else '🔧 Workspace'}  •  Simulated Hour: {current_hour:02d}:00")
st.divider()

# ─── TOP METRICS ──────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
monthly_cost  = df["cost_inr"].sum()
avg_rate      = df["electricity_rate_inr"].mean()
total_kwh     = df["total_kwh"].sum()
anomalies     = df["anomaly"].sum()
peak_rate     = df["electricity_rate_inr"].max()
rl_saving     = (peak_rate - avg_rate) * task_duration * 30

col1.metric("💰 Monthly Cost",     f"Rs {monthly_cost:.0f}",  "-Est.")
col2.metric("⚡ Avg Rate",          f"Rs {avg_rate:.2f}/kWh",  "ToU pricing")
col3.metric("🔌 Total Usage",       f"{total_kwh:.1f} kWh",    "30 days")
col4.metric("🚨 Anomalies Found",   f"{anomalies}",             "flagged")
col5.metric("💚 RL Monthly Saving", f"Rs {rl_saving:.0f}",     "vs peak")

st.divider()

# ─── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🧠 Smart Alert", "📈 LSTM Forecast", "🔍 RF Profiler",
    "🚨 Anomalies", "📊 Clusters", "📉 Bill Trend"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RL SMART ALERT
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("🧠 Q-Learning Smart Scheduler")
    st.caption("Algorithm 3 — Reinforcement Learning decision engine")

    if "qtable" in models and "rl_rates" in models:
        rates   = models["rl_rates"]
        qtable  = models["qtable"]

        def urgency(hour):
            hrs_left = max(0, 22 - hour)
            return 0 if hrs_left > 4 else (1 if hrs_left > 1 else 2)

        pl_idx, pl_label, pl_color = price_level(rates[current_hour % 24])
        urg    = urgency(current_hour)
        state  = (current_hour % 24, pl_idx, urg)
        q_vals = qtable.get(state, np.zeros(3))
        action = int(np.argmax(q_vals))
        action_names = ["▶ Start Now", "⏱ Delay 1 Hour", "⏳ Delay 4 Hours"]
        action_colors= ["#0F6E56",     "#854F0B",          "#185FA5"]

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown(f"**Current Rate:** {pl_label} — Rs {rates[current_hour%24]:.2f}/kWh")
            st.markdown(f"**Urgency Level:** {'🟥 Urgent' if urg==2 else '🟨 Normal' if urg==1 else '🟩 Relaxed'}")

            best_rate   = min(rates)
            best_hour   = int(np.argmin(rates))
            saving      = (rates[current_hour % 24] - best_rate) * task_duration

            if action == 0:
                st.markdown(f"""<div class="alert-box">
                    <b>✅ Recommendation: START NOW</b><br>
                    Current rate is {pl_label}. Good time to run your appliance.<br>
                    Estimated cost: <b>Rs {rates[current_hour%24]*task_duration:.2f}</b>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="alert-peak">
                    <b>⚠️ Recommendation: {action_names[action]}</b><br>
                    Wait until <b>{best_hour:02d}:00</b> — rate drops to Rs {best_rate:.2f}/kWh<br>
                    You will save: <b>Rs {saving:.2f}</b> on this task alone!<br>
                    Monthly saving: <b>Rs {saving*30:.0f}</b> 💰
                </div>""", unsafe_allow_html=True)

        with c2:
            # Q-value bar chart
            fig, ax = plt.subplots(figsize=(5, 3))
            bars = ax.bar(["Start Now","Delay 1hr","Delay 4hrs"],
                          q_vals, color=action_colors, alpha=0.85)
            ax.set_title("Q-Values for Current State", fontsize=11)
            ax.set_ylabel("Q-Value")
            for bar, val in zip(bars, q_vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                        f"{val:.2f}", ha="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Full 24hr schedule
        st.subheader("24-Hour Optimal Schedule")
        schedule = []
        for h in range(24):
            r      = rates[h % 24]
            pl_i, pl_l, _ = price_level(r)
            urg_h  = urgency(h)
            s      = (h % 24, pl_i, urg_h)
            qv     = qtable.get(s, np.zeros(3))
            act    = int(np.argmax(qv))
            sv     = (max(rates) - r) * task_duration
            schedule.append({
                "Hour": f"{h:02d}:00",
                "Rate (Rs/kWh)": round(r, 2),
                "Price Level": pl_l,
                "Recommended Action": action_names[act],
                "Saving vs Peak (Rs)": round(max(0, sv), 2)
            })
        sdf = pd.DataFrame(schedule)

        def highlight_action(row):
            if "Start Now" in row["Recommended Action"] and "CHEAP" in row["Price Level"]:
                return ["background-color: #E1F5EE"] * len(row)
            elif "PEAK" in row["Price Level"]:
                return ["background-color: #FAECE7"] * len(row)
            return [""] * len(row)

        st.dataframe(sdf.style.apply(highlight_action, axis=1), use_container_width=True)
    else:
        st.warning("Run rl_agent.py first to generate Q-table.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — LSTM FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("📈 LSTM — 24-Hour Price Forecast")
    st.caption("Algorithm 1 — Time-series forecasting")

    plot_path = f"plots/lstm_{mode}.png"
    if os.path.exists(plot_path):
        st.image(plot_path, use_container_width=True)
    else:
        st.info("Run lstm_model.py to generate forecast plot.")

    # Hourly rate bar chart from data
    hourly = df.groupby("hour")["electricity_rate_inr"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    colors  = ["#0F6E56" if r < 3.5 else "#854F0B" if r < 7.0 else "#993C1D"
               for r in hourly["electricity_rate_inr"]]
    ax.bar(hourly["hour"], hourly["electricity_rate_inr"], color=colors, alpha=0.85)
    ax.set_title("Average Hourly Electricity Rate (Rs/kWh)", fontsize=12)
    ax.set_xlabel("Hour of Day"); ax.set_ylabel("Rs/kWh")
    ax.set_xticks(range(24))
    patches = [mpatches.Patch(color="#0F6E56", label="Cheap (<3.5)"),
               mpatches.Patch(color="#854F0B", label="Mid (3.5-7)"),
               mpatches.Patch(color="#993C1D", label="Peak (>7)")]
    ax.legend(handles=patches)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    c1, c2, c3 = st.columns(3)
    c1.metric("Cheapest Hour",  f"{hourly.loc[hourly['electricity_rate_inr'].idxmin(),'hour']:02d}:00",
              f"Rs {hourly['electricity_rate_inr'].min():.2f}/kWh")
    c2.metric("Costliest Hour", f"{hourly.loc[hourly['electricity_rate_inr'].idxmax(),'hour']:02d}:00",
              f"Rs {hourly['electricity_rate_inr'].max():.2f}/kWh")
    c3.metric("Daily Rate Range",
              f"Rs {hourly['electricity_rate_inr'].max() - hourly['electricity_rate_inr'].min():.2f}",
              "spread")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RANDOM FOREST PROFILER
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("🔍 Random Forest — Device Bill Profiler")
    st.caption("Algorithm 2 — Energy signature classification")

    dev_cols = [c for c in df.columns if c.endswith("_watts") and c != "total_watts"]
    avg_rate = df["electricity_rate_inr"].mean()
    total_cost = df["cost_inr"].sum()

    breakdown = {}
    for col in dev_cols:
        dev_kwh  = (df[col] / 1000).sum()
        dev_cost = dev_kwh * avg_rate
        breakdown[col.replace("_watts", "")] = {
            "Monthly kWh": round(dev_kwh, 2),
            "Monthly Cost (Rs)": round(dev_cost, 2),
            "Bill Share (%)": round(dev_cost / total_cost * 100, 1)
        }

    bdf = pd.DataFrame(breakdown).T.sort_values("Bill Share (%)", ascending=False)
    st.dataframe(bdf, use_container_width=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bdf["Monthly Cost (Rs)"].sort_values().plot(kind="barh", ax=ax1, color="#185FA5", alpha=0.85)
    ax1.set_title("Monthly Cost by Device (Rs)"); ax1.set_xlabel("Rs")

    ax2.pie(bdf["Bill Share (%)"], labels=bdf.index, autopct="%1.1f%%", startangle=140)
    ax2.set_title("Bill Share by Device")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    top = bdf.index[0]
    st.markdown(f"""<div class="alert-peak">
        🔴 <b>Biggest Offender: {top.upper()}</b> — accounts for
        <b>{bdf.iloc[0]['Bill Share (%)']:.1f}%</b> of your monthly bill
        (Rs {bdf.iloc[0]['Monthly Cost (Rs)']:.2f}/month)
    </div>""", unsafe_allow_html=True)

    img_path = f"plots/rf_importance_{mode}.png"
    if os.path.exists(img_path):
        st.image(img_path, caption="Feature Importances", use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🚨 Isolation Forest — Anomaly Detection")
    st.caption("Algorithm 4 — Unusual consumption detection")

    anomalies_df = df[df["anomaly"] == 1][
        ["timestamp", "hour", "total_watts", "cost_inr", "anomaly_type"]
    ].rename(columns={"anomaly_type": "Type", "total_watts": "Watts", "cost_inr": "Cost (Rs)"})

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Anomalies",   df["anomaly"].sum())
    col2.metric("Anomaly Rate",      f"{df['anomaly'].mean()*100:.1f}%")
    col3.metric("Avg Anomaly Cost",  f"Rs {anomalies_df['Cost (Rs)'].mean():.2f}" if len(anomalies_df) > 0 else "N/A")

    plot_path = f"plots/anomaly_{mode}.png"
    if os.path.exists(plot_path):
        st.image(plot_path, use_container_width=True)

    if len(anomalies_df) > 0:
        st.subheader("Detected Anomaly Log")
        st.dataframe(anomalies_df.reset_index(drop=True), use_container_width=True)

        type_counts = df[df["anomaly"]==1]["anomaly_type"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 3))
        type_counts.plot(kind="bar", ax=ax,
                         color=["#993C1D","#854F0B","#185FA5"], alpha=0.85)
        ax.set_title("Anomaly Types Detected")
        ax.set_xlabel(""); ax.set_ylabel("Count")
        plt.xticks(rotation=15); plt.tight_layout()
        st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — KMEANS CLUSTERS
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("📊 KMeans — Usage Pattern Clusters")
    st.caption("Algorithm 5 — Grouping usage by time patterns")

    for plot in [f"plots/clusters_{mode}.png", f"plots/cluster_cost_{mode}.png"]:
        if os.path.exists(plot):
            st.image(plot, use_container_width=True)

    clustered_path = f"data/{mode}_clustered.csv"
    if os.path.exists(clustered_path):
        cdf = pd.read_csv(clustered_path)
        summary = cdf.groupby("cluster").agg(
            avg_watts=("total_watts","mean"),
            avg_rate=("electricity_rate_inr","mean"),
            avg_cost=("cost_inr","mean"),
            count=("hour","count")
        ).round(2)
        st.dataframe(summary, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — BILL TREND
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.subheader("📉 Linear Regression — Bill Trend & Forecast")
    st.caption("Algorithm 6 — Monthly cost prediction")

    for plot in [f"plots/regression_{mode}.png", f"plots/bill_pie_{mode}.png"]:
        if os.path.exists(plot):
            st.image(plot, use_container_width=True)

    # Daily cost table
    daily = df.groupby("date").agg(
        total_cost=("cost_inr","sum"),
        total_kwh=("total_kwh","sum"),
        avg_rate=("electricity_rate_inr","mean"),
        anomalies=("anomaly","sum")
    ).round(2).reset_index()
    daily.columns = ["Date","Total Cost (Rs)","Total kWh","Avg Rate","Anomalies"]
    st.dataframe(daily, use_container_width=True)

    if "reg_trend" in models:
        last = daily.iloc[-1]
        future_days = []
        for i in range(1, 8):
            future_days.append([len(daily)+i,
                                 float(last["Avg Rate"]),
                                 float(last["Avg Rate"]),
                                 float(last["Total kWh"]),
                                 1 if i%7 >= 5 else 0])
        preds = models["reg_trend"].predict(np.array(future_days))
        st.subheader("7-Day Bill Forecast")
        fdf = pd.DataFrame({
            "Day": [f"Day +{i}" for i in range(1,8)],
            "Predicted Cost (Rs)": [round(p, 2) for p in preds]
        })
        st.dataframe(fdf, use_container_width=True)

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("⚡ Automated Energy Concierge | ML Final Project | "
           "LSTM · Random Forest · Q-Learning · Isolation Forest · KMeans · Linear Regression")