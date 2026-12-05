"""Run with python -m besslab.benchmark [--train --seeds 7 19 42]."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
from .core import Battery, synthetic_prices, split_prices, simulate, summarize
from .policies import NeuralPolicy, threshold_policy, oracle_log

ROOT = Path(__file__).resolve().parents[1]


def digest(frame):
    canonical = frame[["timestamp", "price_aud_mwh"]].copy()
    canonical["timestamp"] = pd.to_datetime(canonical.timestamp).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return hashlib.sha256(canonical.to_csv(index=False, float_format="%.8f", lineterminator="\n").encode()).hexdigest()


def evaluate(train, test, battery=Battery(), models=(), include_oracle=True):
    logs = [simulate(test, lambda *args: 0, battery, "Idle"),
            simulate(test, threshold_policy(train, battery), battery, "Train-only price rule")]
    for model in sorted(models, key=lambda m: m["seed"]):
        if model["battery"] != asdict(battery) or model["train_sha256"] != digest(train):
            raise ValueError("Model configuration or training-data fingerprint does not match.")
        logs.append(simulate(test, NeuralPolicy(model, battery), battery, f"DQN seed {model['seed']}"))
    if include_oracle:
        logs.append(oracle_log(test, battery))
    log = pd.concat(logs, ignore_index=True)
    return log, summarize(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Retrain, using validation for checkpoint selection")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--csv", type=Path, help="Your own licensed half-hourly price CSV")
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.csv) if args.csv else synthetic_prices()
    train, validation, test = split_prices(frame)
    battery = Battery()
    models = []
    for seed in args.seeds:
        path = args.output/f"dqn_seed_{seed}.json"
        if args.train:
            from .train import train_dqn
            print(f"Training seed {seed} for {args.episodes} episodes", flush=True)
            model = train_dqn(train, validation, seed, args.episodes, battery)
            model.update(train_sha256=digest(train), validation_sha256=digest(validation),
                         data_origin="user CSV" if args.csv else "synthetic_prices v1 / seed 2026")
            path.write_text(json.dumps(model, indent=2), encoding="utf-8")
        if path.exists():
            model = json.loads(path.read_text(encoding="utf-8"))
            if model.get("validation_sha256") != digest(validation):
                raise ValueError("Validation fingerprint mismatch; use a fresh output directory or retrain.")
            models.append(model)
    log, metrics = evaluate(train, test, battery, models)
    log.to_csv(args.output/"dispatch.csv", index=False)
    metrics.to_csv(args.output/"metrics.csv", index=False)
    frame.to_csv(args.output/"prices.csv", index=False)
    manifest = dict(data_origin="user CSV" if args.csv else "synthetic demonstration, not market history",
                    fingerprint_format="timestamp ISO seconds, price to 8 decimal places, LF CSV, SHA-256",
                    battery=asdict(battery), python=platform.python_version(),
                    versions={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "streamlit"]},
                    trained_seeds=[m["seed"] for m in models],
                    policy_information="Current interval price assumed known before action; no future prices for rule/DQN",
                    splits={name: dict(start=str(f.timestamp.min()), end=str(f.timestamp.max()),
                                       rows=len(f), sha256=digest(f))
                            for name, f in [("train", train), ("validation", validation), ("test", test)]})
    if args.train:
        manifest["versions"]["torch"] = importlib.metadata.version("torch")
    manifest["dqn_test_summary"] = None
    values = metrics[metrics.strategy.str.startswith("DQN")].net_aud.to_numpy()
    if len(values):
        manifest["dqn_test_summary"] = dict(mean=float(values.mean()), std=float(values.std()),
                                             minimum=float(values.min()), maximum=float(values.max()),
                                             std_convention="population; seeds are not independent market datasets")
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(metrics.round(4).to_string(index=False), flush=True)
    print(f"Artifacts: {args.output}", flush=True)


if __name__ == "__main__":
    main()
