# NSW real-price experiment v0.2

## Registered scope

One complete year of NSW1 prices (2025), one battery configuration and an explicit
chronological split. The experiment was specified before inspecting test controller
results; no test-return-based hyperparameter or seed selection is used.

| Segment | Dates in fixed AEST | Use |
| --- | --- | --- |
| Warm-up | 1–7 January | Past-price lags |
| Training | 8 January–31 August | DQN sampled daily episodes; forecast features may use earlier warm-up history |
| Validation | 1 September–31 October | DQN checkpoint selection; ridge alpha selection |
| Test | 1 November–31 December | Final controller comparison, 61 days / 2,928 decisions |

## Forecast and data timing

AEMO supplies interval-ending five-minute RRP. Subtract five minutes to identify
interval starts, then average exactly six consecutive prices per half hour.
Do not localize the timestamps to Sydney daylight-saving time: NEM time is fixed AEST.
All prices, including negative values and extreme spikes, remain in settlement and scores.

At origin t, feature lags are 1, 2, 3, 4, 48, 49, 96 and 336 half-hours. Features also
include mean/std/median over the previous 48 transformed prices, sin/cos of time,
and seven weekday indicators. Every input price index is strictly less than t.
Prices are transformed with asinh(price/100), standardized using training origins,
and fitted with a direct ridge model producing 48 future prices. The intercept is
unpenalized. Forecasts are inverse-transformed and bounded by training transformed
min/max; realized settlement values are never clipped.

Multi-step training targets all precede 1 September. Alpha is chosen from 1, 10 and
100 using mean validation absolute error across complete 48-step horizons; alpha 1
was selected. Neither forecast model nor DQN weights are refit during testing.
Newly completed test prices enter the next forecast's history, which is legitimate
sequential observation rather than training on future values.

The seasonal forecast copies the previous day's 48 prices in sequence from each
decision origin. Complete-horizon test scores exclude the final 47 origins because
their 24-hour targets leave the supplied year; every control interval still has a
forecast and is included in the dispatch evaluation. First-step forecast scores
use those same complete-horizon origins for consistency.

## Rolling optimization and DQN

The MILP optimizes from the current stored energy through the day's last interval,
subject to converter power, efficiency, SoC and exact terminal-energy constraints.
Binary charge/discharge mode prevents simultaneous cycling at negative prices.
Only the first planned action is executed. The forecast and optimization are
recomputed after the next observed price. Thus the intraday horizon shrinks toward
the common daily terminal target; it does not optimize unrestricted cross-day trades.

The real DQN retains v0.1's architecture, replay and optimization settings, with
160 training episodes for each of seeds 7, 19 and 42. Its price input is changed to
the previous completed price block, while rewards use the true realized price.
The validation selection environment uses that same lag. Training normalization
uses only training prices. The original synthetic weights are also evaluated
unchanged with lagged inputs, explicitly labeled frozen transfer policies.

Both pipeline families can access only historical prices and calendar information,
but DQN's compact observation and MPC's learned forecast trajectory differ. This is
not a controlled comparison of RL versus optimization with identical feature vectors.
All policies share daily start/end energy and the physical feasibility layer.

## Results and interpretation

| Strategy | Net operating value, AUD |
| --- | ---: |
| Lagged-price rule | 210,904.35 |
| Real DQN seed 7 | 146,750.79 |
| Real DQN seed 19 | 210,685.83 |
| Real DQN seed 42 | 222,268.21 |
| Frozen synthetic DQN seed 7 | 250,868.34 |
| Frozen synthetic DQN seed 19 | 250,550.65 |
| Frozen synthetic DQN seed 42 | 247,180.13 |
| Ridge forecast MPC | 216,841.00 |
| Seasonal forecast MPC | 110,893.02 |
| Perfect-foresight upper bound | 461,108.74 |

The real DQN mean is AUD 193,234.94 with population seed standard deviation
AUD 33,207.63; these seed statistics do not estimate market uncertainty.
Ridge MPC exceeds the daily three-seed real-DQN mean on 46 of 61 days, with median
paired daily difference AUD 338.10. This is descriptive, not a significance claim.
The frozen policies do better on this particular held-out window, so neither
retraining nor adding a forecast guarantees improvement. Retraining settings were
not retuned after seeing this outcome.

Forecast MAE/RMSE over complete 48-step horizons: ridge 49.98 / 293.00 AUD/MWh;
seasonal 63.90 / 417.20. First-step MAE: 31.84 versus 64.16. Large RMSE reflects
price spikes that are difficult to predict. A low average forecast error is not
equivalent to capturing profitable extremes.

## Practical limits

This uses final/revised historical RRP, not an original-publication-vintage archive.
It assumes a completed half-hour block is observed at the next decision and does
not reproduce publication delays, gate closure, actual bids or dispatch instructions.
Thirty-minute constant power is a control restriction; actual settlement is five-minute.
There are no network limits, FCAS, fees, capex or detailed degradation. Daily cyclic
energy restricts interday trades. A single region/year and 61-day test window do not
establish commercial value or robustness to market regimes.

Artifact provenance, model parameters, all seed results, forecasts and full per-step
logs are committed. Tests change current/future prices and verify unchanged forecast
inputs and decisions, separately from checking energy and settlement arithmetic.
