# BESS Dispatch Lab

[![checks](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml/badge.svg)](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml)

**v0.3 — Multi-year Australian battery-control validation and lifetime costs.**

Use **AEMO NSW1 2022–2025 prices** to train/select on each prior year and test
2023, 2024 and 2025 in full: **1,096 held-out days**, nine retrained DQN policies,
three ridge forecasters and unfiltered reference policies. An interactive app
compares dispatch, downside risk and editable lifetime battery-cost scenarios.

[中文说明](README.zh-CN.md) · [Real-market method](docs/REAL_MARKET.md) · [Data sources & UNSW resources](docs/DATA_SOURCES.md) · [Data permissions](DATA_LICENSE.md)

## Does it hold up across years and costs?

| Full test year | Rule | Walk-forward DQN, 3-seed mean | Ridge forecast MPC |
| --- | ---: | ---: | ---: |
| 2023 | 552,602 | 1,044,590 | 1,507,758 |
| 2024 | 1,347,930 | 1,539,734 | 2,757,520 |
| 2025 | 1,372,665 | 1,683,246 | 1,947,625 |

Values are **AUD dispatch scores after the legacy throughput proxy**, before
capital investment and lifetime operating costs. No seed is selected on test performance.

Ridge-MPC has the strongest annual result among the causal controllers in each
of these three years. DQN beats the rule on mean annual score, but its paired
seven-day block-bootstrap intervals cross zero in 2024 and 2025. Ridge-MPC's
five best days contribute 22–37% of its positive daily score; its worst 2025 day
loses AUD 32,181. These are material limits to reliability, not hidden exclusions.

Under the default **AUD 16.92m initial capex, 15-year life and 8% discount rate**,
repeating mean annual market conditions gives Ridge-MPC **NPV −AUD 6.10m** and
the three DQN scenarios mean NPV **−AUD 10.99m**. These account for operating
costs, availability, simplified fading, pack replacement and disposal. They
start from gross electricity revenue so the legacy wear proxy is not counted twice.

The conclusion is cost-sensitive: scaling pack/BOP costs to 60% of the reference
at the same 8% discount rate gives Ridge-MPC **+AUD 2.71m NPV**. This is a scenario,
not a quote or an investment forecast. Aging scales cash flows rather than
rerunning dispatch; FCAS and other revenue streams are excluded.

![Multi-year validation and economic scenarios](docs/multiyear-results.png)

[Full method, cost sources and limitations](docs/MULTIYEAR_METHOD.md) ·
[Annual audit](artifacts/multiyear/annual.csv) · [Economic scenarios](artifacts/multiyear/economics.csv) ·
[Cost sensitivity](artifacts/multiyear/cost_sensitivity.csv)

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

Select **Multi-year validation & costs** in the real-data sidebar for the new
year-by-year comparison, downside diagnostics and adjustable economic analysis.
Change capex, O&M, discount rate, life, availability, fade or replacement cost,
then click **Recalculate costs**. The original v0.2 replay remains available.

![Multi-year interface](docs/multiyear-preview.png)
![Editable lifetime cost scenarios](docs/cost-preview.png)

Select **Run an interactive experiment** in the real-data sidebar to recompute
1–7 held-out days with editable capacity, power, efficiency and throughput cost.
All 11 controllers run again: DQN performs inference with frozen weights and MPC
solves fresh schedules. Changed battery settings are explicitly labeled as DQN
transfer experiments, not retraining. Export dispatch, metrics and run settings.
The published 61-day benchmark remains unchanged. GitHub hosts the source;
there is currently no public hosted app. [Step-by-step Chinese guide](docs/QUICKSTART.zh-CN.md).

![Real-market interface](docs/real-app-preview.png)

![Interactive experiment with editable battery parameters](docs/interactive-experiment.png)

## Original v0.2 experiment (retained for comparison)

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

Bundled multi-year results and models need no network access to inspect:

```bash
python -m unittest discover -s tests -v
python -m besslab.multiyear_report
python -m besslab.multiyear  # full replay; can take several minutes
```

To retrain annual models, install `requirements-train.txt` and run
`python -m besslab.multiyear --train`. `--year 2024` limits the run to one fold.
Source downloads and the fixed splits are documented in [MULTIYEAR_METHOD](docs/MULTIYEAR_METHOD.md).

The commands below reproduce the original v0.2 experiment:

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
| `besslab/multiyear.py`, `artifacts/multiyear/` | Annual walk-forward models, complete logs and reliability metrics |
| `besslab/economics.py`, `besslab/multiyear_ui.py` | Lifetime cost accounting, sensitivity and interactive comparison |

## Attribution and next steps

Data are authored by **Australian Energy Market Operator (AEMO)** and used under its
[Copyright Permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions),
with attribution and transformation details in [DATA_LICENSE.md](DATA_LICENSE.md).
The MIT [LICENSE](LICENSE) applies to original code, not a relicensing of AEMO data.
This project is not endorsed by AEMO or UNSW.

The project grew from the author's coursework but does not distribute instructor
templates, submitted assignments or course data. The next useful extensions are
other regions, point-in-time AEMO predispatch forecasts, stronger forecast-aware
DQN states, aging-aware redispatch, realistic bid timing and risk-aware objectives.
