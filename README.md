# BESS Dispatch Lab

[![checks](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml/badge.svg)](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml)

**v0.2 — Australian real-price replay with forecast-driven battery control.**

Compare forecast-driven rolling optimization, a lagged-price rule, retrained Double DQN,
and the original frozen synthetic DQN on **AEMO NSW1 2025 electricity prices**.
An interactive Streamlit app makes the price forecasts, physical constraints and results inspectable.

[中文说明](README.zh-CN.md) · [Real-market method](docs/REAL_MARKET.md) · [Data sources & UNSW resources](docs/DATA_SOURCES.md) · [Data permissions](DATA_LICENSE.md)

![NSW held-out comparison](docs/real-benchmark.png)

## Run the demo

Python 3.11 is tested. From the repository directory:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The default screen shows the recorded real-price experiment. No account, API key,
commercial optimizer or PyTorch installation is needed to inspect it. NumPy runs
the bundled JSON networks. The original configurable synthetic sandbox is still
available from the price-source selector.

Select **Run an interactive experiment** in the real-data sidebar to recompute
1–7 held-out days with editable capacity, power, efficiency and throughput cost.
All 11 controllers run again: DQN performs inference with frozen weights and MPC
solves fresh schedules. Changed battery settings are explicitly labeled as DQN
transfer experiments, not retraining. Export dispatch, metrics and run settings.
The published 61-day benchmark remains unchanged. GitHub hosts the source;
there is currently no public hosted app. [Step-by-step Chinese guide](docs/QUICKSTART.zh-CN.md).

![Real-market interface](docs/real-app-preview.png)

![Interactive experiment with editable battery parameters](docs/interactive-experiment.png)

## What was compared?

40 MWh / 10 MW battery, 95% one-way efficiency, SoC 20–80%, daily start/end SoC 50%,
AUD 1.1/MWh AC-throughput cost. The test period is **1 November–31 December 2025**.

| Controller | 61-day simulated net operating value (AUD) |
| --- | ---: |
| Idle | 0 |
| Lagged-price quartile rule | 210,904 |
| Real-data DQN, mean of 3 seeds | 193,235 |
| Real-data DQN, seed range | 146,751–222,268 |
| Frozen synthetic DQN, mean of 3 seeds | 249,533 |
| Ridge-forecast rolling optimization | 216,841 |
| Previous-day forecast rolling optimization | 110,893 |
| Perfect-foresight optimization upper bound | 461,109 |

**The forecast controller does not beat every DQN.** It beats the mean retrained
DQN and the seasonal-forecast MPC here, but falls below the frozen synthetic policies.
All seeds and negative daily outcomes are retained. This is one historical test
window, not evidence of universal superiority.

The ridge forecast's complete-horizon test MAE is **49.98 AUD/MWh**, versus **63.90**
for previous-day seasonal persistence. Lower forecast error and higher dispatch
value are different objectives. All numbers are hypothetical replay values;
there is no actual trading or hardware dispatch.

## Information and evaluation

- Source: 105,120 official five-minute AEMO RRP observations, transformed into
  17,520 half-hour blocks. The simulator holds power constant within each block;
  this preserves the sum of six five-minute settlement cash flows.
- Clock: fixed **AEST (UTC+10), no daylight saving**. Source interval-end timestamps
  are converted to control-block starts; duplicates or missing intervals fail validation.
- Split: January 1–7 is lag warm-up; January 8–August trains DQN; September–October
  selects checkpoints/forecast regularization; November–December is test.
- DQN/rule observe the **previous completed block price**, never the current realized
  settlement price. Forecasts use strictly past prices and known calendar variables.
- MPC forecasts through day-end, solves a constrained MILP each half hour, executes
  only its first action and replans. All controllers have the same physical/terminal constraints.
- The perfect-foresight oracle sees the future and is an upper bound, not a deployable competitor.

The DQN architecture remains 5–32–32–3. The real-data version is retrained with lagged
price input. Original synthetic weights are shown separately as **frozen transfer baselines**.
MPC uses a richer forecast trajectory from the same available historical information;
this compares controller pipelines, not identical-feature learning algorithms.

AEMO historical prices can be revised. This replay uses final historical values
and assumes a completed block is available at the next decision; it is not an
archive of original publication times. Real bidding, dispatch instructions,
network constraints, fees, FCAS, capital costs and detailed aging are outside scope.

## Reproduce

The transformed real-price extract and inference artifacts are bundled.

```bash
python -m unittest discover -s tests -v
python -m besslab.real_market
```

To fetch the original official monthly CSVs and regenerate the extract:

```bash
python -m besslab.aemo --year 2025 --region NSW1
```

To retrain the forecast model and all three real-data DQN seeds:

```bash
python -m pip install -r requirements-train.txt
python -m besslab.real_market --train --episodes 160
```

Raw monthly CSVs are cached locally and ignored by Git. Exact URLs, original-byte
SHA-256 hashes, retrieval time and transformation rules are in
[data provenance](data/aemo/provenance.json). Forecast weights, selection history,
DQN weights, metrics, daily returns and the compressed per-step audit log are in
`artifacts/real/`. No pickle is loaded.

The original synthetic experiment remains reproducible with
`python -m besslab.benchmark`. Its current-price observation is deliberately
idealized and must not be mixed with the causal real-price results.

## Repository map

| Path | Purpose |
| --- | --- |
| `besslab/aemo.py` | Official download, validation, timestamp alignment and provenance |
| `besslab/forecast.py` | Causal direct 48-step ridge forecasting and seasonal baseline |
| `besslab/real_market.py` | Fixed-split training and all-policy real-price replay |
| `besslab/core.py` | AC-side battery physics and terminal-reachable constraint layer |
| `besslab/policies.py` | Rule, portable DQN inference and MILP optimization |
| `app.py`, `besslab/real_ui.py` | Interactive synthetic and real-price views |
| `data/aemo/`, `artifacts/real/` | Attributed price extract, models, results and provenance |
| `tests/` | Physical invariants, no-future-information tests, replay and UI checks |

## Attribution and next steps

Data are authored by **Australian Energy Market Operator (AEMO)** and used under its
[Copyright Permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions),
with attribution and transformation details in [DATA_LICENSE.md](DATA_LICENSE.md).
The MIT [LICENSE](LICENSE) applies to original code, not a relicensing of AEMO data.
This project is not endorsed by AEMO or UNSW.

The project grew from the author's coursework but does not distribute instructor
templates, submitted assignments or course data. The next useful extensions are
multiple years/regions, point-in-time AEMO predispatch forecasts, stronger
forecast-aware DQN states, realistic bid timing and risk-aware objectives.
