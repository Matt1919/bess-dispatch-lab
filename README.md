# BESS Dispatch Lab

[![checks](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml/badge.svg)](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml)

A reproducible battery energy-arbitrage demo comparing a price rule, Double DQN,
and a perfect-foresight optimization upper bound. Built to make the engineering
assumptions and evaluation inspectable, with an interactive Streamlit interface.

[中文说明](README.zh-CN.md) · [Model card](docs/MODEL_CARD.md) · [Method](docs/METHOD.md)

**Status: v0.1, synthetic-data demonstration.** This is not a market-validated trading
system or a forecasting model. No course dataset, instructor template, submitted
assignment notebook or original coursework weights are distributed.

![Seven-day held-out synthetic benchmark](docs/benchmark.png)

## Run the interactive demo

Python 3.11 is the tested version. From this repository directory:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The bundled small JSON networks run with NumPy; PyTorch is **not** needed for the
demo. There is no notebook prerequisite, account, API key or paid optimizer.
If model files are absent, the demo still runs the rule and oracle.

The interface supports battery parameter changes, daily test-window selection,
strategy comparison, dispatch/SoC charts, CSV downloads and uploading your own
half-hourly price CSV. Changing the battery or dataset hides the bundled DQN models,
because they were not trained for the new configuration.

![Interactive comparison screen](docs/app-preview.png)

## Reproduce the benchmark

```bash
python -m besslab.benchmark
python -m unittest discover -s tests -v
```

To train the three networks again on CPU:

```bash
python -m pip install -r requirements-train.txt
python -m besslab.benchmark --train --seeds 7 19 42 --episodes 160
```

The generator creates 42 synthetic days, split into 28 training, 7 validation and
7 test days. Price thresholds and normalization use training data only. Validation
selects the best checkpoint every 10 episodes. The test set is not used for that
selection. All three seeds are reported; the highest test seed is not selected.
Artifacts record the split dates, SHA-256 fingerprints, settings and package versions.

| Policy | Held-out net operating value (AUD) |
| --- | ---: |
| Idle | 0.00 |
| Training-price quartile rule | 13,320.14 |
| DQN seed 7 | 22,054.70 |
| DQN seed 19 | 22,032.65 |
| DQN seed 42 | 22,086.35 |
| Perfect foresight, continuous power | 26,095.25 |

These are simulated cash flows for a **40 MWh / 10 MW battery on invented prices**,
not income claims or evidence of real-market superiority. The oracle knows the
entire day's future prices and has a larger action space. It is an upper bound,
not a deployable peer. Repeated seeds measure training variability on one fixture,
not generalization across market regimes.

## What is being demonstrated?

- AC-side power accounting with separate charging and discharging losses.
- Shared power, SoC and daily terminal-energy constraints for all policies.
- A feasibility layer that can override policy requests, with its intervention rate reported.
- A train-only rule baseline, validation-selected Double DQN, and a binary-mode MILP oracle.
- Tests for energy conservation, negative prices, cyclic closure, chronology and UI interaction.
- Reproducible training and lightweight inference without serialized Python objects.

The policy observes the current interval price before acting. That information is
not necessarily available at actual bid submission time. Forecasting and realistic
market timing are explicit next steps. Daily cyclic closure also limits cross-day
arbitrage; all compared policies use that same restriction.

## Bring your own prices

```csv
timestamp,price_aud_mwh
2025-01-01 00:00:00,70.2
2025-01-01 00:30:00,65.1
```

Supply at least 12 complete days with 48 records each. Use strictly increasing,
timezone-naive timestamps in one documented fixed market time zone. Missing,
duplicate, irregular or non-finite records are rejected. Negative prices are valid.
Do not include confidential or unlicensed data in a public fork.

```bash
python -m besslab.benchmark --csv data/private/prices.csv --train --output artifacts/private
```

## Repository map

```text
app.py                 Interactive comparison and dispatch traces
besslab/core.py        Physical model, data validation and chronology
besslab/policies.py    Rule, NumPy DQN inference and MILP oracle
besslab/train.py       Optional CPU Double-DQN training
besslab/benchmark.py   Reproducible CLI and artifact provenance
artifacts/             Synthetic fixture, JSON policies, logs and metrics
tests/                 Physics, data, artifacts and Streamlit interaction tests
docs/                  Method, model card and static benchmark figure
```

## Origin and license

The topic grew from the author's university coursework on AI for energy storage.
This repository uses a newly written simulator, training loop, benchmark and UI.
It changes the physical convention, time resolution, parameters, data and evaluation
from the course exercise. It must not be presented as a reproduction of course results.

Original repository code and generated synthetic artifacts are offered under the
[MIT License](LICENSE). Dependencies retain their own licenses. No rights are
asserted over the original coursework materials or third-party archive collections.

## Next research steps

1. Add an appropriately licensed public market dataset and document bid-time information.
2. Compare forecast-driven rolling-horizon optimization with DQN and stronger causal rules.
3. Test multiple seasons/regimes, forecast error, battery sizes and degradation assumptions.
4. Extend beyond a single unconstrained battery only after validating the baseline.

Avoid describing this release as production dispatch, a novel RL algorithm, a
price forecaster, real-grid validation or investment-return evidence.
