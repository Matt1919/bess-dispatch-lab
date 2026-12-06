"""Annual walk-forward NSW evaluation; all fitting precedes each test year."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .core import Battery, validate_prices, simulate, summarize
from .benchmark import digest
from .forecast import HORIZON, predict, seasonal, select_forecaster, score_forecasts
from .policies import NeuralPolicy, threshold_policy, oracle_log
from .real_market import ROOT, rolling_log

OUT = ROOT/"artifacts"/"multiyear"
YEARS = (2023, 2024, 2025)


def year_path(year):
    if year == 2025:
        return ROOT/"data/aemo/NSW1_2025_30min.csv"
    return ROOT/f"data/multiyear/{year}/NSW1_{year}_30min.csv"


def split_fold(frame, year):
    frame = validate_prices(frame)
    first, stop = pd.Timestamp(year-1, 1, 1), pd.Timestamp(year+1, 1, 1)
    if frame.timestamp.iloc[0] != first or frame.timestamp.iloc[-1] != stop-pd.Timedelta(minutes=30):
        raise ValueError("A fold requires the complete prior and test calendar years")
    frame["observed_price"] = frame.price_aud_mwh.shift(1)
    train = frame[(frame.timestamp >= first+pd.Timedelta(days=7)) &
                  (frame.timestamp < pd.Timestamp(year-1, 9, 1))].copy()
    validation = frame[(frame.timestamp >= pd.Timestamp(year-1, 9, 1)) &
                       (frame.timestamp < pd.Timestamp(year, 1, 1))].copy()
    test = frame[frame.timestamp >= pd.Timestamp(year, 1, 1)].copy()
    return frame, train, validation, test


def daily_stats(log, battery=Battery()):
    rows = []
    for (name, day), g in log.groupby(["strategy", log.timestamp.dt.date], sort=True):
        rows.append(dict(strategy=name, date=str(day), revenue_aud=float(g.revenue_aud.sum()),
                         net_aud=float(g.net_aud.sum()), throughput_mwh=float(g.grid_mw.abs().sum()*battery.dt_hours),
                         discharged_mwh=float(-g.grid_mw.clip(upper=0).sum()*battery.dt_hours),
                         efc=float((g.energy_mwh-g.energy_before_mwh).abs().sum()/(2*battery.capacity_mwh)),
                         projection_rate=float(g.projected.mean())))
    return pd.DataFrame(rows)


def risk_stats(daily):
    rows = []
    for name, g in daily.groupby("strategy", sort=False):
        g = g.sort_values("date")
        values = g.net_aud.to_numpy()
        curve = np.r_[0, np.cumsum(values)]
        positive = np.maximum(values, 0)
        months = pd.to_datetime(g.date).dt.to_period("M")
        rows.append(dict(strategy=name, days=len(g), positive_days=int((values > 1e-6).sum()),
                         positive_day_fraction=float((values > 1e-6).mean()), worst_day_aud=float(values.min()),
                         worst_month_aud=float(g.groupby(months).net_aud.sum().min()),
                         max_drawdown_aud=float((np.maximum.accumulate(curve)-curve).max()),
                         top5_positive_day_share=float(np.sort(positive)[-5:].sum()/positive.sum()) if positive.sum() else 0,
                         throughput_mwh=float(g.throughput_mwh.sum()), efc=float(g.efc.sum())))
    return pd.DataFrame(rows)


def paired_comparison(daily, year):
    """Exploratory circular 7-day block bootstrap; not independent-year evidence."""
    table = daily.pivot(index="date", columns="strategy", values="net_aud").sort_index()
    dqns = [f"Walk-forward DQN seed {seed}" for seed in (7, 19, 42)]
    table["Walk-forward DQN mean"] = table[dqns].mean(axis=1)
    rows = []
    for name in ["Walk-forward DQN mean", "Ridge forecast MPC", "Seasonal forecast MPC"]:
        delta = (table[name]-table["Lagged-price rule"]).to_numpy()
        rng = np.random.default_rng(2026)
        starts = rng.integers(0, len(delta), size=(2000, int(np.ceil(len(delta)/7))))
        indices = ((starts[:, :, None]+np.arange(7)) % len(delta)).reshape(2000, -1)[:, :len(delta)]
        estimates = delta[indices].mean(axis=1)
        lo, hi = np.quantile(estimates, [0.025, 0.975])
        rows.append(dict(year=year, strategy=name, baseline="Lagged-price rule",
                         mean_daily_advantage_aud=float(delta.mean()), total_advantage_aud=float(delta.sum()),
                         fraction_days_better=float((delta > 0).mean()),
                         bootstrap_daily_low_aud=float(lo), bootstrap_daily_high_aud=float(hi)))
    return pd.DataFrame(rows)


def run_fold(year, train_models=False, episodes=160):
    output = OUT/str(year)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.concat([pd.read_csv(year_path(y)) for y in (year-1, year)], ignore_index=True)
    frame, train, validation, test = split_fold(frame, year)
    b = Battery()
    train_stop, val_stop = int(validation.index[0]), int(test.index[0])
    fingerprints = dict(train_sha256=digest(train), validation_sha256=digest(validation))
    path = output/"forecast_model.json"
    prices, timestamps = frame.price_aud_mwh.to_numpy(), frame.timestamp.to_numpy()
    if train_models:
        print(f"{year}: fitting forecast on {year-1}, validation Sep–Dec", flush=True)
        forecast = select_forecaster(prices, timestamps, train_stop, val_stop)
        forecast.update(**fingerprints, forecast_fit_sha256=digest(frame.iloc[:train_stop]))
        path.write_text(json.dumps(forecast, indent=2), encoding="utf-8")
    forecast = json.loads(path.read_text(encoding="utf-8"))
    if any(forecast.get(k) != v for k, v in fingerprints.items()) or forecast["forecast_fit_sha256"] != digest(frame.iloc[:train_stop]):
        raise ValueError("Forecast training/validation identity mismatch")
    models = []
    for seed in (7, 19, 42):
        path = output/f"dqn_seed_{seed}.json"
        if train_models:
            from .train import train_dqn
            print(f"{year}: training DQN seed {seed}, {episodes} episodes", flush=True)
            model = train_dqn(train, validation, seed, episodes, b, signal_column="observed_price")
            model.update(**fingerprints, training_year=year-1, test_year=year)
            path.write_text(json.dumps(model, indent=2), encoding="utf-8")
        model = json.loads(path.read_text(encoding="utf-8"))
        if any(model.get(k) != v for k, v in fingerprints.items()):
            raise ValueError("DQN training/validation identity mismatch")
        models.append(model)
    signal = test.observed_price.to_numpy()
    logs = [simulate(test, lambda *args: 0, b, "Idle", signal),
            simulate(test, threshold_policy(train, b), b, "Lagged-price rule", signal)]
    for model in models:
        logs.append(simulate(test, NeuralPolicy(model, b), b, f"Walk-forward DQN seed {model['seed']}", signal))
    for seed in (7, 19, 42):
        model = json.loads((ROOT/f"artifacts/dqn_seed_{seed}.json").read_text(encoding="utf-8"))
        logs.append(simulate(test, NeuralPolicy(model, b), b, f"Frozen synthetic DQN {seed}", signal))
    origins = test.index.to_numpy()
    ridge = np.array([predict(forecast, prices, timestamps, int(i)) for i in origins])
    seasonal_values = np.array([seasonal(prices, int(i)) for i in origins])
    valid = origins+HORIZON <= len(prices)
    targets = np.array([prices[i:i+HORIZON] for i in origins[valid]])
    scores = []
    for name, values in [("Ridge forecast MPC", ridge), ("Seasonal forecast MPC", seasonal_values)]:
        print(f"{year}: {name}, {len(test)} sequential decisions", flush=True)
        logs.append(rolling_log(test, values, b, name))
        scores.append(dict(year=year, strategy=name, **score_forecasts(targets, values[valid])))
    print(f"{year}: perfect-foresight upper bounds", flush=True)
    logs.append(oracle_log(test, b))
    log = pd.concat(logs, ignore_index=True)
    daily = daily_stats(log, b)
    annual = summarize(log).merge(risk_stats(daily), on="strategy")
    annual.insert(0, "year", year)
    daily.insert(0, "year", year)
    log.to_csv(output/"dispatch.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    daily.to_csv(output/"daily.csv", index=False)
    annual.to_csv(output/"annual.csv", index=False)
    pd.DataFrame(scores).to_csv(output/"forecast_scores.csv", index=False)
    paired_comparison(daily, year).to_csv(output/"paired_comparison.csv", index=False)
    manifest = dict(version="0.3", test_year=year, training_year=year-1, **fingerprints,
                    data_sha256=digest(frame), test_sha256=digest(test), battery=asdict(b),
                    train_start=str(train.timestamp.min()), train_end=str(train.timestamp.max()),
                    validation_start=str(validation.timestamp.min()), validation_end=str(validation.timestamp.max()),
                    test_start=str(test.timestamp.min()), test_end=str(test.timestamp.max()),
                    test_days=int(len(test)/48), dqn_episodes=episodes,
                    forecasts_frozen_during_test=True, algorithms_selected_retrospectively=True,
                    limitations=["Final historical prices, no publication-vintage reconstruction", "NSW only",
                                 "Daily cyclic energy and 30-minute constant power", "No actual bid/dispatch reconstruction",
                                 "Frozen synthetic models are retrospective reference policies"])
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(annual[["year", "strategy", "net_aud", "worst_day_aud"]].round(2).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=YEARS)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--episodes", type=int, default=160)
    args = parser.parse_args()
    for year in (args.year,) if args.year else YEARS:
        run_fold(year, args.train, args.episodes)


if __name__ == "__main__":
    main()
