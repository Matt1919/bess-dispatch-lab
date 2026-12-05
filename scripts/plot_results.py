"""Optional README figure: pip install matplotlib; python scripts/plot_results.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
metrics = pd.read_csv(root/"artifacts"/"metrics.csv")
logs = pd.read_csv(root/"artifacts"/"dispatch.csv", parse_dates=["timestamp"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
fig.patch.set_facecolor("#FAFCFE")
colors = ["#B7C5D5", "#7597B3", "#087F8C", "#1598A4", "#60B8BC", "#DBA450"]
labels = ["Idle", "Price rule", "DQN · seed 7", "DQN · seed 19", "DQN · seed 42", "Perfect foresight*"]
axes[0].barh(labels, metrics.net_aud, color=colors)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 32000)
for i, value in enumerate(metrics.net_aud):
    axes[0].text(value+450, i, f"{value:,.0f}", va="center", fontsize=9)
axes[0].set_xlabel("Seven-day net operating value (AUD)")
axes[0].set_title("Policy comparison", loc="left", pad=16)
day = logs[(logs.strategy == "DQN seed 7") & (logs.timestamp.dt.date == logs.timestamp.dt.date.min())]
axes[1].plot([0]+[(i+1)*0.5 for i in range(len(day))], [50]+(day.soc*100).tolist(), color="#087F8C", linewidth=2)
axes[1].axhline(20, color="#9BAAB9", linestyle="--", linewidth=1)
axes[1].axhline(80, color="#9BAAB9", linestyle="--", linewidth=1)
axes[1].scatter([0, 24], [50, 50], color="#172B4D", s=28, zorder=3)
axes[1].set_ylim(10, 90)
axes[1].set_xlim(0, 24)
axes[1].set_xticks([0, 6, 12, 18, 24])
axes[1].set_xlabel("Hour of day")
axes[1].set_ylabel("State of charge (%)")
axes[1].set_title("First held-out day · DQN seed 7", loc="left", pad=16)
fig.suptitle("BESS Dispatch Lab", x=0.045, ha="left", fontsize=20, fontweight="bold", color="#172B4D")
fig.text(0.045, 0.89, "Synthetic prices · 40 MWh / 10 MW · 95% one-way efficiency · cyclic daily energy", color="#566B80")
fig.text(0.045, 0.025, "*Knows future prices; optimization upper bound. Simulated values are not evidence of real-market returns.", fontsize=9, color="#566B80")
fig.tight_layout(rect=[0.025, 0.065, 0.995, 0.86], w_pad=3)
fig.savefig(root/"docs"/"benchmark.png", dpi=170, facecolor=fig.get_facecolor())
