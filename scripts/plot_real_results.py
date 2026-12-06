"""Optional static report: python scripts/plot_real_results.py (requires matplotlib)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
m = pd.read_csv(root/"artifacts"/"real"/"metrics.csv").set_index("strategy")
daily = pd.read_csv(root/"artifacts"/"real"/"daily_metrics.csv", parse_dates=["date"])
pivot = daily.pivot(index="date", columns="strategy", values="net_aud")
real = m[m.index.str.startswith("Real DQN")].net_aud
frozen = m[m.index.str.startswith("Frozen")].net_aud
labels = ["Lagged-price rule", "Real DQN (mean, seed range)", "Frozen DQN (mean, seed range)",
          "Ridge forecast MPC", "Seasonal forecast MPC", "Perfect foresight*"]
values = np.array([m.loc["Lagged-price rule", "net_aud"], real.mean(), frozen.mean(),
                   m.loc["Ridge forecast MPC", "net_aud"], m.loc["Seasonal forecast MPC", "net_aud"],
                   m.loc["Perfect foresight (upper bound)", "net_aud"]])/1000
lo = np.array([0, real.mean()-real.min(), frozen.mean()-frozen.min(), 0, 0, 0])/1000
hi = np.array([0, real.max()-real.mean(), frozen.max()-frozen.mean(), 0, 0, 0])/1000
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
colors = ["#7597B3", "#527BB5", "#63728C", "#087F8C", "#60B8BC", "#DBA450"]
axes[0].barh(labels, values, xerr=np.array([lo, hi]), color=colors, capsize=3)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 540)
axes[0].set_xlabel("61-day net operating value (thousand AUD)")
axes[0].set_title("Held-out controller comparison", loc="left", fontweight="bold")
for i, value in enumerate(values):
    axes[0].text(value+hi[i]+6, i, f"{value:.1f}", va="center", fontsize=9)
series = {"Ridge MPC": pivot["Ridge forecast MPC"],
          "Real DQN mean": pivot.filter(like="Real DQN").mean(axis=1),
          "Frozen DQN mean": pivot.filter(like="Frozen").mean(axis=1),
          "Price rule": pivot["Lagged-price rule"]}
for (name, values_day), color in zip(series.items(), ["#087F8C", "#527BB5", "#63728C", "#7597B3"]):
    axes[1].plot(pivot.index, values_day.cumsum()/1000, label=name, color=color, linewidth=2)
axes[1].set_title("Cumulative simulated value", loc="left", fontweight="bold")
axes[1].set_ylabel("Thousand AUD")
axes[1].tick_params(axis="x", labelrotation=25)
axes[1].legend(frameon=False, fontsize=9)
fig.patch.set_facecolor("#FAFCFE")
fig.suptitle("BESS Dispatch Lab · NSW real-price replay", x=0.03, ha="left", fontsize=19, fontweight="bold", color="#172B4D")
fig.text(0.03, 0.89, "AEMO NSW1 · November–December 2025 test · 40 MWh / 10 MW · historical information only (except oracle)", color="#566B80")
fig.text(0.03, 0.02, "Data: AEMO. *Perfect-foresight upper bound. Hypothetical dispatch values, not actual trading profits. Bars show all 3 DQN seeds.", fontsize=9, color="#566B80")
fig.tight_layout(rect=[0.01, 0.055, 0.995, 0.85], w_pad=2)
fig.savefig(root/"docs"/"real-benchmark.png", dpi=170, facecolor=fig.get_facecolor())
