"""Causal baselines, JSON neural inference, and an explicitly noncausal oracle."""
import json
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from .core import Battery, observation, simulate, validate_prices


def threshold_policy(train, battery=Battery()):
    low, high = np.quantile(train.price_aud_mwh, [0.25, 0.75])
    def act(energy, price, step, steps):
        return battery.power_mw if price < low else -battery.power_mw if price > high else 0.0
    return act


class NeuralPolicy:
    def __init__(self, artifact, battery=Battery()):
        self.artifact = artifact
        self.battery = battery
        self.layers = [(np.array(layer["weight"]), np.array(layer["bias"]))
                       for layer in artifact["layers"]]

    @classmethod
    def load(cls, path, battery=Battery()):
        return cls(json.loads(path.read_text(encoding="utf-8")), battery)

    def __call__(self, energy, price, step, steps):
        a = self.artifact
        x = observation(energy, price, step, steps, a["price_mean"], a["price_std"], self.battery)
        for i, (weight, bias) in enumerate(self.layers):
            x = weight @ x + bias
            if i < len(self.layers)-1:
                x = np.maximum(x, 0)
        return [0.0, self.battery.power_mw, -self.battery.power_mw][int(x.argmax())]


def oracle_day(prices, battery=Battery(), initial_energy=None):
    """Daily perfect-foresight MILP, continuous power and binary charge mode.

    A generous upper bound, not a deployable strategy. Binary mode prevents
    simultaneous charge/discharge, including at negative electricity prices.
    """
    b, n = battery, len(prices)
    initial_energy = b.initial_energy if initial_energy is None else initial_energy
    # Variables: charge[n], discharge[n], energy_after[n], mode[n].
    cost = np.r_[(prices+b.degradation_per_mwh)*b.dt_hours,
                 (-prices+b.degradation_per_mwh)*b.dt_hours, np.zeros(2*n)]
    lower = np.r_[np.zeros(2*n), np.full(n, b.soc_min*b.capacity_mwh), np.zeros(n)]
    upper = np.r_[np.full(2*n, b.power_mw), np.full(n, b.soc_max*b.capacity_mwh), np.ones(n)]
    lower[3*n-1] = upper[3*n-1] = b.initial_energy
    matrix = np.zeros((3*n, 4*n))
    lo, hi = np.zeros(3*n), np.zeros(3*n)
    for t in range(n):
        matrix[t, t] = -b.eta_charge*b.dt_hours
        matrix[t, n+t] = b.dt_hours/b.eta_discharge
        matrix[t, 2*n+t] = 1
        if t:
            matrix[t, 2*n+t-1] = -1
        else:
            lo[t] = hi[t] = initial_energy
        matrix[n+t, t], matrix[n+t, 3*n+t] = 1, -b.power_mw
        lo[n+t], hi[n+t] = -np.inf, 0
        matrix[2*n+t, n+t], matrix[2*n+t, 3*n+t] = 1, b.power_mw
        lo[2*n+t], hi[2*n+t] = -np.inf, b.power_mw
    result = milp(cost, integrality=np.r_[np.zeros(3*n), np.ones(n)],
                  bounds=Bounds(lower, upper), constraints=LinearConstraint(matrix, lo, hi),
                  options={"time_limit": 20, "mip_rel_gap": 1e-8})
    if not result.success:
        raise RuntimeError(f"Oracle did not converge: {result.message}")
    return result.x[:n]-result.x[n:2*n]


def oracle_log(frame, battery=Battery()):
    import pandas as pd
    logs = []
    validated = validate_prices(frame, battery)
    for _, day in validated.groupby(validated.timestamp.dt.date):
        powers = oracle_day(day.price_aud_mwh.to_numpy(), battery)
        logs.append(simulate(day, lambda e, p, t, n: powers[t], battery,
                             "Perfect foresight (upper bound)"))
    return pd.concat(logs, ignore_index=True)
