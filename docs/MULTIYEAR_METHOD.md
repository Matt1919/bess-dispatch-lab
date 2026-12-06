# Multi-year validation and battery economics

## Fixed design for this release

NSW1 AEMO final historical prices for 2022–2025 are used. Complete test years are
2023, 2024 and 2025 (365 + 366 + 365 = 1,096 days). Every fold has its own forecast
model and three Double-DQN models. The preceding year's January 8–August 31 trains
DQN; September–December selects its checkpoint. January 1–7 provides lag warm-up.
The ridge forecaster fits labels strictly before September and selects alpha on
complete 48-step validation horizons strictly before the test year.

All test decisions use only completed price blocks. The first test decision can
use the preceding December 31 history. Models are frozen for the entire test year,
while features update as new past prices become available. Rule thresholds come
from the training segment. Each DQN uses 160 episodes and seeds 7, 19 and 42;
no test-year outcome selects a seed, checkpoint, hyperparameter or training length.
The model architecture and forecast features are unchanged from v0.2.

This is retrospective algorithm research: the design was developed after these
historical years. The temporal split prevents direct fitting on test-year labels;
it does not turn the experiment into a prospectively registered trading trial.
The old synthetic DQN weights are retained as frozen reference policies. The
2025-trained real DQN from v0.2 is **not** used to claim out-of-sample 2023/2024 results.

All policies use 40 MWh nameplate / 10 MW, 95% one-way efficiency, 20–80% SoC,
daily start/end SoC 50%, and half-hour constant power. Thus usable energy is 24 MWh,
not 40 MWh. The dispatch objective retains the original AUD 1.1/MWh AC-throughput
proxy so this release tests existing controllers rather than silently retuning them.
The MILP oracle sees actual future prices and remains an upper bound.

## What reliability means here

Annual results retain every seed, adverse year and negative day. We report annual
electricity trading revenue, dispatch score after the old throughput proxy,
worst day/month, fraction of positive days, maximum drawdown from an initial zero
cumulative balance, and the share of positive daily score from the best five days.
EFC is the sum of absolute DC energy changes divided by twice nameplate capacity.
Projection rate reports how often physical/terminal constraints change a requested
action, not a hardware safety failure.

Paired daily differences against the lagged-price rule use a circular seven-day
block bootstrap, 2,000 resamples with fixed random seed 2026. Reported 95% intervals
describe sensitivity to resampling that year, not certainty about new market regimes.
They assume local stationarity; rare price spikes and just three test years limit
inference. The mean of three DQN seeds is a reporting statistic, not an implemented
ensemble trading policy. No single overall ranking proves a strategy is dependable.

## Capital, operating and replacement costs

The default capital reference is **CSIRO GenCost 2024–25 Final, Table B.5**, the
2024 four-hour row: battery AUD 274/kWh and balance of plant AUD 149/kWh, total
AUD 423/kWh. We express BOP as 149 × 4 = AUD 596/kW, giving AUD 16.92 million
for 40 MWh / 10 MW before extra site costs. This published reference is a
scenario anchor, not a current quote, a verified 10 MW site estimate or a claim
that our restricted usable duration equals the source's four-hour plant.

[Source report](https://www.csiro.au/-/media/Energy/GenCost/GenCost2024-25Final_20250626-2.pdf).

The following defaults are **illustrative analyst assumptions**, not values
attributed to GenCost or manufacturer warranties:

| Parameter | Default |
| --- | ---: |
| Additional site/connection cost | AUD 0 (user must supply site-specific extras) |
| Fixed operating/maintenance cost, excluding replacement | 1% of initial capex/year |
| Variable O&M on total AC import + export | AUD 0.50/MWh |
| Economic life / discount rate | 15 years / 8% |
| Availability | 97% |
| Calendar SoH loss | 1 percentage point/year |
| Cycling life to 80% SoH, excluding calendar loss | 6,000 EFC |
| Replacement trigger / replacement cost | 80% SoH / 70% of original battery-pack cost |
| Decommissioning / salvage | 2% / 0% of initial capex at project end |

Costs are split by energy (kWh) and power (kW), with extra site cost separate.
Fixed O&M here excludes augmentation. In contrast, [NREL's 2024 ATB](https://atb.nlr.gov/electricity/2024/utility-scale_battery_storage)
includes augmentation in its 2.5% fixed-O&M assumption. We do not combine that
augmentation-inclusive rate with our explicit replacement expense.

## Cash-flow accounting and its limits

Start from **gross trading revenue** (sales minus purchased electricity). Physical
charging/discharging losses are already in those cash flows. Do not subtract the
dispatcher's legacy AUD 1.1/MWh wear proxy again. We instead deduct explicit fixed
O&M, variable O&M, replacement and terminal decommissioning, plus initial capex.
The policies still optimize their original proxy; this economic layer evaluates
them and does not retrain them with a new reward.

Each lifetime scenario repeats either one whole test year's revenue/throughput/EFC,
or the equal-weight mean of all three years. There is no escalation, currency
conversion or CPI normalization: historical nominal AUD values are reused as a
constant nominal cash-flow scenario with a nominal discount rate. This is not
a claim about future market prices or a historical project investment return.

For each project year, availability × average SoH scales gross revenue and
throughput. SoH loss = calendar loss + (1 − replacement threshold) × annual
EFC / cycle life. The annual scaling and cycle loss are solved consistently.
This approximation does **not** redispatch an aging battery, model nonlinear
cycle aging/temperature, represent exact outage timing, or preserve every
half-hour schedule under a changed capacity. Individual efficiency remains fixed.

At the start of the next year after SoH reaches the threshold, replace the pack
and reset SoH to 100%; the BOP is retained. Replacement is charged at that year's
start, operations at year-end, and disposal/salvage at the final year-end. No pack
is replaced after the project ends. Annual checks can overshoot the threshold
within a year. There is no separate within-year replacement downtime model.

NPV = −initial investment + discounted operating/terminal cash flows − discounted
replacement payments. Equivalent annual value is NPV divided by the discount
annuity factor. A negative value means this particular arbitrage scenario fails
to recover the assumed costs at the selected discount rate. Required extra annual
revenue is the constant end-of-year payment that would close that gap; it is not
evidence that an FCAS/capacity contract can supply it. Idle includes purchasing a
battery and never dispatching it; **not building** has a separate NPV of zero.

The exported sensitivity grid scales pack and BOP costs by 0.6/1.0/1.4 and tests
discount rates of 4/8/12%, without changing dispatch. The interface allows further
changes to O&M, life, fade, cycles, availability and replacement cost.

## Reproduction and provenance

```bash
python -m besslab.aemo --year 2022 --output data/multiyear/2022
python -m besslab.aemo --year 2023 --output data/multiyear/2023
python -m besslab.aemo --year 2024 --output data/multiyear/2024
# NSW 2025 already bundled under data/aemo; each year has its own provenance.
python -m pip install -r requirements-train.txt
python -m besslab.multiyear --train
python -m besslab.multiyear_report
```

Omit `--train` to replay bundled models. `--year 2024` restricts the run to one
complete fold. Full replay solves more than 100,000 forecast-control MILPs and may
take several minutes; the UI reads verified results and recalculates only cash flows.
Each fold includes raw-source references, data fingerprints, model selection
history, daily/annual reports and compressed per-decision logs.

Public AEMO final/revised prices are not a point-in-time data-vintage archive.
Actual market bidding, dispatch instructions, network charges/constraints, FCAS,
tax, debt and project-specific engineering remain outside scope. Multi-year NSW
validation adds evidence, not operational approval or a profitability guarantee.
