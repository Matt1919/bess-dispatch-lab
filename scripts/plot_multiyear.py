"""Static figures generated from the completed, unfiltered annual results."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
annual = pd.read_csv(ROOT/"artifacts/multiyear/annual.csv")
economic = pd.read_csv(ROOT/"artifacts/multiyear/economics.csv")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
names = ["Lagged-price rule", "Walk-forward DQN mean", "Ridge forecast MPC", "Seasonal forecast MPC"]
colors = ["#73869B", "#087F8C", "#4063A8", "#C18A3A"]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
years = sorted(annual.year.unique())
for k, (name, color) in enumerate(zip(names, colors)):
    rows = annual[annual.strategy.str.startswith("Walk-forward DQN")] if name.endswith("mean") else annual[annual.strategy == name]
    values = rows.groupby("year").net_aud.mean().reindex(years)/1e6
    position = np.arange(len(years))+(k-1.5)*0.18
    axes[0].bar(position, values, width=0.17, label=name, color=color)
    if name.endswith("mean"):
        extrema = rows.groupby("year").net_aud.agg(["min", "max"]).reindex(years)/1e6
        axes[0].errorbar(position, values, yerr=[values-extrema["min"], extrema["max"]-values], fmt="none", color="#152D40", capsize=4)
axes[0].set_xticks(np.arange(len(years)), years)
axes[0].set_ylabel("Annual dispatch score (AUD million)")
axes[0].set_title("Train/select on prior year; test the whole next year")
axes[0].axhline(0, color="#222222", linewidth=.7)
axes[0].legend(fontsize=8)
eco = economic[economic.market_scenario == "Mean of test years"]
values = []
for name in names:
    rows = eco[eco.strategy.str.startswith("Walk-forward DQN")] if name.endswith("mean") else eco[eco.strategy == name]
    values.append(rows.npv_aud.mean()/1e6)
axes[1].barh(names, values, color=colors)
axes[1].axvline(0, color="#222222", linewidth=.7)
axes[1].set_xlabel("15-year scenario NPV (AUD million)")
axes[1].set_title("After capex, O&M, aging and replacement")
axes[1].invert_yaxis()
for i, value in enumerate(values):
    axes[1].text(value, i, f" {value:.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=9)
axes[1].margins(x=.2)
fig.suptitle("BESS Dispatch Lab | NSW 2023–2025 reliability and cost check", fontweight="bold")
fig.text(.02, .02, "DQN whiskers = three-seed range, not confidence intervals. NPV repeats mean annual market conditions; default costs are scenarios.\n"
                   "Dispatch score includes legacy throughput proxy; lifecycle cash flow starts from gross revenue to avoid double counting.", fontsize=8, color="#526477")
fig.tight_layout(rect=[0,.09,1,.94])
fig.savefig(ROOT/"docs/multiyear-results.png", dpi=160)
plt.close(fig)
