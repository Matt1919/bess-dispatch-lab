"""NSW 2025 causal replay: forecast MPC versus retrained and frozen Double DQN."""
import argparse
from dataclasses import asdict
import json
import importlib.metadata
import platform
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .core import Battery, validate_prices, simulate, summarize
from .benchmark import digest
from .policies import NeuralPolicy, threshold_policy, oracle_day, oracle_log
from .forecast import LOOKBACK, HORIZON, predict, seasonal, select_forecaster, score_forecasts

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"/"aemo"/"NSW1_2025_30min.csv"
OUT = ROOT/"artifacts"/"real"


def prepare(frame):
    frame = validate_prices(frame)
    if frame.timestamp.iloc[0] != pd.Timestamp("2025-01-01") or frame.timestamp.iloc[-1] != pd.Timestamp("2025-12-31 23:30"):
        raise ValueError("This registered experiment requires the complete NSW 2025 year")
    frame["observed_price"] = frame.price_aud_mwh.shift(1)
    train = frame[(frame.timestamp >= "2025-01-08") & (frame.timestamp < "2025-09-01")].copy()
    validation = frame[(frame.timestamp >= "2025-09-01") & (frame.timestamp < "2025-11-01")].copy()
    test = frame[frame.timestamp >= "2025-11-01"].copy()
    return frame, train, validation, test


def rolling_log(test, forecasts, battery=Battery(), name="Forecast MPC"):
    if np.asarray(forecasts).shape != (len(test), HORIZON) or not np.isfinite(forecasts).all():
        raise ValueError("One finite 48-step forecast is required for each decision")
    forecast_rows = iter(forecasts)
    def action(energy, observed_price, step, steps):
        forecast = next(forecast_rows)
        # Replan every control block, execute only the first action; the daily
        # horizon shrinks to the identical terminal energy used by DQN/baselines.
        return float(oracle_day(forecast[:steps-step], battery, initial_energy=energy)[0])
    return simulate(test, action, battery, name, decision_prices=test.observed_price.to_numpy())


def daily_report(logs):
    rows = []
    for (strategy, date), g in logs.groupby(["strategy", logs.timestamp.dt.date]):
        rows.append(dict(strategy=strategy, date=str(date), net_aud=float(g.net_aud.sum()),
                         revenue_aud=float(g.revenue_aud.sum()), degradation_aud=float(g.degradation_aud.sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--skip-mpc", action="store_true", help="Diagnostic run only; cannot produce the full comparison")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame, train, validation, test = prepare(pd.read_csv(DATA))
    prices, timestamps = frame.price_aud_mwh.to_numpy(), frame.timestamp.to_numpy()
    train_stop, val_stop = int(validation.index[0]), int(test.index[0])
    battery = Battery()
    forecast_path = args.output/"forecast_model.json"
    if args.train or not forecast_path.exists():
        print("Fitting direct 48-step forecasts; choosing alpha on validation MAE", flush=True)
        forecaster = select_forecaster(prices, timestamps, train_stop, val_stop)
        forecaster.update(train_sha256=digest(frame.iloc[:train_stop]), validation_sha256=digest(validation))
        forecast_path.write_text(json.dumps(forecaster, indent=2), encoding="utf-8")
    else:
        forecaster = json.loads(forecast_path.read_text())
    if forecaster["train_sha256"] != digest(frame.iloc[:train_stop]) or forecaster["validation_sha256"] != digest(validation):
        raise ValueError("Forecast artifact does not match the current training/validation prices")
    models = []
    for seed in (7, 19, 42):
        path = args.output/f"dqn_seed_{seed}.json"
        if args.train:
            from .train import train_dqn
            print(f"Training causal real-data DQN seed {seed}", flush=True)
            model = train_dqn(train, validation, seed, args.episodes, battery, signal_column="observed_price")
            model.update(train_sha256=digest(train), validation_sha256=digest(validation),
                         data_origin="AEMO NSW1 2025; previous completed 30-minute price block")
            path.write_text(json.dumps(model, indent=2), encoding="utf-8")
        if not path.exists():
            raise ValueError("Missing real-data DQN models; run with --train first")
        model = json.loads(path.read_text())
        if model["train_sha256"] != digest(train) or model["validation_sha256"] != digest(validation):
            raise ValueError("DQN artifact fingerprints do not match")
        models.append(model)
    test_origins = test.index.to_numpy()
    forecasts = np.array([predict(forecaster, prices, timestamps, int(i)) for i in test_origins])
    seasonal_forecasts = np.array([seasonal(prices, int(i)) for i in test_origins])
    valid = test_origins+HORIZON <= len(prices)
    targets = np.array([prices[i:i+HORIZON] for i in test_origins[valid]])
    forecast_scores = [dict(model="Direct ridge", **score_forecasts(targets, forecasts[valid])),
                       dict(model="Previous-day seasonal", **score_forecasts(targets, seasonal_forecasts[valid]))]
    pd.DataFrame(forecast_scores).to_csv(args.output/"forecast_metrics.csv", index=False)
    preview = test[["timestamp", "price_aud_mwh", "observed_price"]].copy()
    preview["ridge_next_price"] = forecasts[:, 0]
    preview["seasonal_next_price"] = seasonal_forecasts[:, 0]
    preview.to_csv(args.output/"forecast_trace.csv", index=False)
    logs = [simulate(test, lambda *args: 0, battery, "Idle", test.observed_price.to_numpy()),
            simulate(test, threshold_policy(train, battery), battery, "Lagged-price rule", test.observed_price.to_numpy())]
    for model in models:
        logs.append(simulate(test, NeuralPolicy(model, battery), battery,
                             f"Real DQN seed {model['seed']}", test.observed_price.to_numpy()))
    # Frozen old synthetic models are explicitly transfer baselines, not retrained models.
    for seed in (7, 19, 42):
        model = json.loads((ROOT/"artifacts"/f"dqn_seed_{seed}.json").read_text())
        logs.append(simulate(test, NeuralPolicy(model, battery), battery,
                             f"Frozen synthetic DQN {seed}", test.observed_price.to_numpy()))
    if not args.skip_mpc:
        for name, values in [("Ridge forecast MPC", forecasts), ("Seasonal forecast MPC", seasonal_forecasts)]:
            print(f"Rolling optimization: {name}, {len(test)} decisions", flush=True)
            started = time.monotonic()
            logs.append(rolling_log(test, values, battery, name))
            print(f"Completed in {time.monotonic()-started:.1f}s", flush=True)
    print("Solving perfect-foresight daily upper bounds", flush=True)
    logs.append(oracle_log(test, battery))
    log = pd.concat(logs, ignore_index=True)
    metrics = summarize(log)
    metrics.to_csv(args.output/"metrics.csv", index=False)
    daily = daily_report(log)
    daily.to_csv(args.output/"daily_metrics.csv", index=False)
    # Gzip keeps the per-step, per-policy audit log compact; no object serialization.
    log.to_csv(args.output/"dispatch.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    manifest = dict(version="0.2", experiment="NSW1 2025, fixed chronological split", battery=asdict(battery),
                    python=platform.python_version(),
                    versions={name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy")},
                    dqn_training_episodes={str(m["seed"]): m["requested_episodes"] for m in models},
                    data_sha256=digest(frame), train_sha256=digest(train), validation_sha256=digest(validation),
                    test_sha256=digest(test), region="NSW1", year=2025, test_days=61,
                    forecast_alpha=forecaster["alpha"], dqn_seeds=[7, 19, 42],
                    test_start=str(test.timestamp.min()), test_end=str(test.timestamp.max()),
                    information="Only completed price blocks. Current/future realized RRP excluded from decisions except oracle.",
                    settlement="Six 5-minute RRP values averaged; constant power for each 30-minute block.",
                    forecast_fitting="Training labels end before 2025-09-01; validation ends before 2025-11-01; no test refitting.",
                    observation_features="DQN uses previous block price, SoC and time; MPC uses forecast trajectory built from past prices/time.",
                    caveats=["Final historical prices are not a publication-vintage archive", "No actual bidding/dispatch reconstruction", "Single region/year", "Daily cyclic energy", "No network constraints, fees, FCAS or capex"],
                    full_comparison=not args.skip_mpc)
    values = metrics[metrics.strategy.str.startswith("Real DQN")].net_aud.to_numpy()
    manifest["real_dqn_test"] = dict(mean=float(values.mean()), std=float(values.std()), min=float(values.min()), max=float(values.max()))
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(metrics.round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(forecast_scores).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
