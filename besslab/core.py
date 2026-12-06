"""AC-side battery model and identical cyclic constraints for every policy."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Battery:
    capacity_mwh: float = 40.0
    power_mw: float = 10.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.2
    soc_max: float = 0.8
    initial_soc: float = 0.5
    degradation_per_mwh: float = 1.1
    dt_hours: float = 0.5

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Battery parameters must be finite.")
        if min(self.capacity_mwh, self.power_mw, self.dt_hours) <= 0:
            raise ValueError("Capacity, power and interval must be positive.")
        if not 0 < self.eta_charge <= 1 or not 0 < self.eta_discharge <= 1:
            raise ValueError("Efficiencies must be in (0, 1].")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError("Invalid SoC limits.")
        if not self.soc_min <= self.initial_soc <= self.soc_max:
            raise ValueError("Initial SoC is outside the limits.")
        if self.degradation_per_mwh < 0:
            raise ValueError("Degradation cost must be nonnegative.")

    @property
    def initial_energy(self):
        return self.initial_soc * self.capacity_mwh


def transition(energy, requested_mw, remaining, battery):
    """Positive power imports from grid. Project onto a terminal-reachable set.

    remaining is the number of intervals AFTER this one. No future prices are
    used. Every daily episode ends at initial_energy, including RL episodes.
    """
    b = battery
    if not np.isfinite(energy) or not np.isfinite(requested_mw):
        raise ValueError("Energy and power must be finite.")
    if remaining < 0 or int(remaining) != remaining:
        raise ValueError("remaining must be a nonnegative integer.")
    if not b.soc_min * b.capacity_mwh - 1e-8 <= energy <= b.soc_max * b.capacity_mwh + 1e-8:
        raise ValueError("Stored energy is outside battery limits.")
    max_gain = b.power_mw * b.eta_charge * b.dt_hours
    max_loss = b.power_mw / b.eta_discharge * b.dt_hours
    low = max(b.soc_min*b.capacity_mwh, energy-max_loss,
              b.initial_energy-remaining*max_gain)
    high = min(b.soc_max*b.capacity_mwh, energy+max_gain,
               b.initial_energy+remaining*max_loss)
    if low > high + 1e-8:
        raise ValueError("State cannot reach the required terminal energy.")
    request = float(np.clip(requested_mw, -b.power_mw, b.power_mw))
    delta = request*b.dt_hours*(b.eta_charge if request >= 0 else 1/b.eta_discharge)
    next_energy = float(np.clip(energy+delta, low, high))
    actual_delta = next_energy-energy
    actual = (actual_delta/(b.dt_hours*b.eta_charge) if actual_delta >= 0
              else actual_delta*b.eta_discharge/b.dt_hours)
    return next_energy, actual


def validate_prices(frame, battery=Battery()):
    required = {"timestamp", "price_aud_mwh"}
    if not required.issubset(frame.columns):
        raise ValueError("CSV needs timestamp and price_aud_mwh columns.")
    df = frame[list(sorted(required))].copy()
    df["timestamp"] = pd.to_datetime(df.timestamp, errors="raise")
    if df.timestamp.isna().any() or df.timestamp.dt.tz is not None:
        raise ValueError("Use finite, timezone-naive timestamps in a fixed market time zone.")
    df["price_aud_mwh"] = pd.to_numeric(df.price_aud_mwh, errors="raise")
    if not np.isfinite(df.price_aud_mwh).all():
        raise ValueError("Prices must be finite; negative prices are supported.")
    if len(df) < 48 or not df.timestamp.is_monotonic_increasing or df.timestamp.duplicated().any():
        raise ValueError("Use at least one complete day, strictly increasing timestamps.")
    interval = pd.Timedelta(hours=battery.dt_hours)
    if not (df.timestamp.diff().iloc[1:] == interval).all():
        raise ValueError("Missing or irregular intervals: do not silently interpolate prices.")
    steps = round(24/battery.dt_hours)
    if not np.isclose(steps*battery.dt_hours, 24):
        raise ValueError("Interval must divide a 24-hour day.")
    for _, day in df.groupby(df.timestamp.dt.date):
        if len(day) != steps or day.timestamp.iloc[0] != day.timestamp.iloc[0].normalize():
            raise ValueError("Every episode must be a complete midnight-to-midnight day.")
    return df.reset_index(drop=True)


def synthetic_prices(days=42, seed=2026):
    """Original synthetic half-hourly fixture; NOT historical market data."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-01", periods=days*48, freq="30min")
    hour = times.hour.to_numpy()+times.minute.to_numpy()/60
    offset = np.repeat(rng.normal(0, 9, days), 48)
    prices = (65 + 85*np.exp(-((hour-18.5)/2.0)**2)
              - 85*np.exp(-((hour-12)/2.8)**2) + offset + rng.normal(0, 7, len(times)))
    spikes = rng.random(len(times)) < 0.015
    prices += spikes*rng.uniform(80, 180, len(times))
    return pd.DataFrame({"timestamp": times, "price_aud_mwh": prices})


def split_prices(frame):
    """Chronological split by whole days: 2/3 train, 1/6 validation, rest test."""
    df = validate_prices(frame)
    days = df.timestamp.dt.normalize().unique()
    if len(days) < 12:
        raise ValueError("At least 12 complete days are needed for train/validation/test.")
    a, b = len(days)*2//3, len(days)*5//6
    dates = df.timestamp.dt.normalize()
    return (df[dates < days[a]].reset_index(drop=True),
            df[(dates >= days[a]) & (dates < days[b])].reset_index(drop=True),
            df[dates >= days[b]].reset_index(drop=True))


def observation(energy, price, step, steps, mean, std, battery):
    angle = 2*np.pi*step/steps
    return np.array([energy/battery.capacity_mwh, (price-mean)/max(std, 1.0),
                     np.sin(angle), np.cos(angle), (steps-step)/steps], dtype=np.float32)


def simulate(frame, policy, battery=Battery(), name="policy", decision_prices=None):
    df = validate_prices(frame, battery)
    signals = df.price_aud_mwh.to_numpy() if decision_prices is None else np.asarray(decision_prices, dtype=float)
    if signals.shape != (len(df),) or not np.isfinite(signals).all():
        raise ValueError("Decision-price signals must be finite and aligned with all intervals")
    rows = []
    for _, day in df.groupby(df.timestamp.dt.date, sort=True):
        energy = battery.initial_energy
        prices = day.price_aud_mwh.to_numpy()
        for step, (timestamp, price) in enumerate(zip(day.timestamp, prices)):
            signal = float(signals[day.index[step]])
            request = float(policy(energy, signal, step, len(day)))
            before = energy
            energy, actual = transition(energy, request, len(day)-step-1, battery)
            revenue = -actual*battery.dt_hours*price
            degradation = abs(actual)*battery.dt_hours*battery.degradation_per_mwh
            rows.append(dict(timestamp=timestamp, strategy=name, price_aud_mwh=price,
                             decision_price_aud_mwh=signal,
                             requested_mw=request, grid_mw=actual, energy_before_mwh=before,
                             energy_mwh=energy, soc=energy/battery.capacity_mwh,
                             revenue_aud=revenue, degradation_aud=degradation,
                             net_aud=revenue-degradation,
                             projected=abs(request-actual)>1e-6))
    return pd.DataFrame(rows)


def summarize(log):
    records = []
    for strategy, g in log.groupby("strategy", sort=False):
        ends = g.groupby(g.timestamp.dt.date).tail(1)
        starts = g.groupby(g.timestamp.dt.date).head(1)
        records.append(dict(strategy=strategy, revenue_aud=g.revenue_aud.sum(),
                            degradation_aud=g.degradation_aud.sum(), net_aud=g.net_aud.sum(),
                            min_soc=g.soc.min(), max_soc=g.soc.max(),
                            max_terminal_error_mwh=float(np.max(np.abs(
                                ends.energy_mwh.to_numpy()-starts.energy_before_mwh.to_numpy()))),
                            projection_rate=float(g.projected.mean())))
    return pd.DataFrame(records)
