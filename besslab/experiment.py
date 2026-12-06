"""On-demand historical experiments; bundled models remain frozen."""
import json
import numpy as np
import pandas as pd
from .core import Battery, simulate, summarize
from .forecast import predict, seasonal
from .policies import NeuralPolicy, threshold_policy, oracle_log
from .real_market import ROOT, DATA, OUT, prepare, rolling_log


def run_experiment(start, days=1, battery=Battery()):
    """Recompute 1–7 whole held-out days without changing published artifacts."""
    start = pd.Timestamp(start)
    if pd.isna(start) or start.tz is not None or start != start.normalize():
        raise ValueError("Choose a whole day in fixed AEST, without a timezone suffix")
    if isinstance(days, bool) or not isinstance(days, (int, np.integer)) or not 1 <= days <= 7:
        raise ValueError("Choose between 1 and 7 days")
    end = start + pd.Timedelta(days=int(days))
    if start < pd.Timestamp("2025-11-01") or end > pd.Timestamp("2026-01-01"):
        raise ValueError("The entire experiment must fall in November–December 2025")
    if battery.dt_hours != 0.5:
        raise ValueError("These data and models require half-hour control blocks")
    frame, train, _, _ = prepare(pd.read_csv(DATA))
    test = frame[(frame.timestamp >= start) & (frame.timestamp < end)].copy()
    signal = test.observed_price.to_numpy()
    logs = [simulate(test, lambda *args: 0, battery, "Idle", signal),
            simulate(test, threshold_policy(train, battery), battery, "Lagged-price rule", signal)]
    for folder, prefix in [(OUT, "Real DQN seed"), (ROOT/"artifacts", "Frozen synthetic DQN")]:
        for seed in (7, 19, 42):
            model = json.loads((folder/f"dqn_seed_{seed}.json").read_text(encoding="utf-8"))
            name = f"{prefix} {seed}"
            if battery != Battery():
                name += " (battery transfer)"
            logs.append(simulate(test, NeuralPolicy(model, battery), battery, name, signal))
    model = json.loads((OUT/"forecast_model.json").read_text(encoding="utf-8"))
    prices, timestamps = frame.price_aud_mwh.to_numpy(), frame.timestamp.to_numpy()
    forecasts = np.array([predict(model, prices, timestamps, int(i)) for i in test.index])
    previous_day = np.array([seasonal(prices, int(i)) for i in test.index])
    logs.append(rolling_log(test, forecasts, battery, "Ridge forecast MPC"))
    logs.append(rolling_log(test, previous_day, battery, "Seasonal forecast MPC"))
    logs.append(oracle_log(test, battery))
    log = pd.concat(logs, ignore_index=True)
    return log, summarize(log)
