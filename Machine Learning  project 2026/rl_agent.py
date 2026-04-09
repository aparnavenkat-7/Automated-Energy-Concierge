"""
rl_agent.py — Q-Learning Reinforcement Learning Scheduler
Automated Energy Concierge | ML Final Project
Learns the optimal time to run heavy appliances to minimize cost
State  : (current_hour, price_level, task_urgency)
Actions: 0=Start Now, 1=Delay 1hr, 2=Delay 4hrs
Reward : +ve for cheap hours, -ve for missing deadline
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, os, random
from collections import defaultdict

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ─── CONFIG ───────────────────────────────────────────────────────────────────
ACTIONS      = [0, 1, 2]          # Start Now, Delay 1hr, Delay 4hrs
ACTION_NAMES = ["Start Now", "Delay 1hr", "Delay 4hrs"]
EPISODES     = 3000
ALPHA        = 0.1                # Learning rate
GAMMA        = 0.95               # Discount factor
EPSILON      = 1.0                # Exploration rate
EPSILON_MIN  = 0.01
EPSILON_DECAY= 0.995
DEADLINE_HR  = 22                 # Must finish task by 10 PM

# Price levels: 0=cheap(<3.5), 1=mid(3.5-7), 2=peak(>7)
def price_level(rate):
    if rate < 3.5:  return 0
    elif rate < 7.0: return 1
    else:            return 2

# Urgency: 0=relaxed(>4hrs to deadline), 1=normal, 2=urgent(<=1hr)
def urgency_level(hour):
    hrs_left = max(0, DEADLINE_HR - hour)
    if hrs_left > 4:   return 0
    elif hrs_left > 1: return 1
    else:              return 2

# ─── ENVIRONMENT ──────────────────────────────────────────────────────────────
class EnergyEnv:
    def __init__(self, rates):
        self.rates    = rates        # list of 24 hourly rates
        self.hour     = 0
        self.done     = False
        self.task_hrs = 6            # task takes 6 hours (e.g. kiln)

    def reset(self):
        self.hour = random.randint(0, 16)   # start anywhere before 5 PM
        self.done = False
        return self._state()

    def _state(self):
        rate   = self.rates[self.hour % 24]
        pl     = price_level(rate)
        urg    = urgency_level(self.hour)
        return (self.hour % 24, pl, urg)

    def step(self, action):
        rate     = self.rates[self.hour % 24]
        pl       = price_level(rate)
        hrs_left = max(0, DEADLINE_HR - self.hour)

        if action == 0:   # Start Now
            # Reward = savings vs peak rate * task hours
            peak_rate   = 8.8
            cost_now    = rate * self.task_hrs
            cost_peak   = peak_rate * self.task_hrs
            savings     = cost_peak - cost_now

            if pl == 0:        reward = +15.0    # Cheap hour — great!
            elif pl == 1:      reward = +2.0     # Mid hour — okay
            else:              reward = -10.0    # Peak — bad choice

            if hrs_left < self.task_hrs:
                reward -= 20.0                   # Deadline penalty
            self.done = True

        elif action == 1:  # Delay 1hr
            self.hour += 1
            if self.hour >= DEADLINE_HR:
                reward = -15.0                   # Missed deadline
                self.done = True
            else:
                future_rate = self.rates[self.hour % 24]
                reward = 1.0 if price_level(future_rate) < pl else -1.0

        elif action == 2:  # Delay 4hrs
            self.hour += 4
            if self.hour >= DEADLINE_HR:
                reward = -20.0                   # Big deadline miss
                self.done = True
            else:
                future_rate = self.rates[self.hour % 24]
                reward = 3.0 if price_level(future_rate) < pl else -2.0

        next_state = self._state()
        return next_state, reward, self.done

# ─── Q-LEARNING AGENT ─────────────────────────────────────────────────────────
class QLearningAgent:
    def __init__(self):
        self.q_table  = defaultdict(lambda: np.zeros(len(ACTIONS)))
        self.epsilon  = EPSILON

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(ACTIONS)
        return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state, done):
        current_q  = self.q_table[state][action]
        future_q   = 0 if done else np.max(self.q_table[next_state])
        target     = reward + GAMMA * future_q
        self.q_table[state][action] += ALPHA * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

# ─── TRAIN ────────────────────────────────────────────────────────────────────
def train(mode="household"):
    print(f"\nQ-Learning Training — {mode} mode ({EPISODES} episodes)")
    df    = pd.read_csv(f"data/{mode}_energy.csv")
    rates = df.groupby("hour")["electricity_rate_inr"].mean().values  # 24 avg rates

    env   = EnergyEnv(rates)
    agent = QLearningAgent()

    rewards_log  = []
    epsilon_log  = []

    for ep in range(EPISODES):
        state      = env.reset()
        total_rew  = 0
        steps      = 0

        while not env.done and steps < 24:
            action              = agent.choose_action(state)
            next_state, rew, done = env.step(action)
            agent.learn(state, action, rew, next_state, done)
            state      = next_state
            total_rew += rew
            steps     += 1

        agent.decay_epsilon()
        rewards_log.append(total_rew)
        epsilon_log.append(agent.epsilon)

        if (ep + 1) % 500 == 0:
            avg = np.mean(rewards_log[-500:])
            print(f"  Episode {ep+1:>4} | Avg Reward: {avg:+.2f} | ε: {agent.epsilon:.3f}")

    # ─── PLOT TRAINING ────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
    window = 100
    smoothed = pd.Series(rewards_log).rolling(window).mean()
    ax1.plot(rewards_log, alpha=0.3, color="#185FA5")
    ax1.plot(smoothed, color="#185FA5", linewidth=2, label=f"{window}-ep avg")
    ax1.set_title(f"Q-Learning Training Rewards — {mode}")
    ax1.set_ylabel("Total Reward"); ax1.legend()

    ax2.plot(epsilon_log, color="#993C1D", linewidth=1.5)
    ax2.set_title("Epsilon Decay (Exploration → Exploitation)")
    ax2.set_ylabel("Epsilon"); ax2.set_xlabel("Episode")

    plt.tight_layout()
    plt.savefig(f"plots/rl_training_{mode}.png", dpi=150)
    plt.close()

    # ─── LEARNED POLICY ───────────────────────────────────────────────────────
    print(f"\nLearned Policy ({mode}) — Best action per hour:")
    print(f"  {'Hour':<6} {'Rate':>8}  {'Price':<10} {'Best Action':<14} {'Saving vs Peak'}")
    print("  " + "-"*58)

    peak_rate  = max(rates)
    savings_total = 0
    best_start_hour = None
    best_saving     = -999

    for hour in range(24):
        rate  = rates[hour]
        pl    = price_level(rate)
        urg   = urgency_level(hour)
        state = (hour, pl, urg)
        act   = int(np.argmax(agent.q_table[state]))
        tag   = ["CHEAP 🟢","MID   🟡","PEAK  🔴"][pl]
        saving= (peak_rate - rate) * 6   # 6hr task
        if act == 0 and saving > best_saving:
            best_saving     = saving
            best_start_hour = hour
        savings_total += max(0, saving) if act == 0 else 0
        print(f"  {hour:02d}:00  Rs {rate:.2f}/kWh  {tag}  → {ACTION_NAMES[act]:<14} Rs {saving:+.2f}")

    print(f"\n  RECOMMENDATION:")
    print(f"  Start heavy appliance at {best_start_hour:02d}:00")
    print(f"  Estimated saving vs running at peak: Rs {best_saving:.2f}")
    print(f"  That's Rs {best_saving*30:.0f} saved per month!")

    # ─── SAVE ─────────────────────────────────────────────────────────────────
    joblib.dump(dict(agent.q_table), f"models/qtable_{mode}.pkl")
    joblib.dump(rates,               f"models/rl_rates_{mode}.pkl")
    print(f"\n  Q-table saved : models/qtable_{mode}.pkl")
    print(f"  Plot saved    : plots/rl_training_{mode}.png")
    return agent, rates

# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for mode in ["household", "workspace"]:
        train(mode)
    print("\nAll 6 algorithms done!")
    print("Final step: python app.py  (Streamlit dashboard)")