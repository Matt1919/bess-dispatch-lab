# Synthetic benchmark method and reproducibility (v0.1)

For the default v0.2 real-price experiment, see [REAL_MARKET.md](REAL_MARKET.md).
The current-price observation assumption below applies only to the synthetic/custom sandbox.

## Battery

Energy E is in MWh, power P is measured at the AC grid connection in MW,
and interval duration dt is in hours. Positive P imports electricity.

```text
E_next = E + eta_charge * P * dt            if P >= 0
E_next = E + P * dt / eta_discharge         if P < 0
cash_flow = -P * dt * price
throughput_cost = abs(P) * dt * degradation_per_mwh
net = cash_flow - throughput_cost
```

Default capacity is 40 MWh; grid power is limited to ±10 MW; one-way efficiencies
are 0.95; SoC bounds are 0.2–0.8; start and end of each day are fixed to 0.5.
The degradation proxy is AUD 1.1 per MWh of AC throughput. It is illustrative.

After each action the next energy is projected onto the intersection of physical
limits, one-step reachable energy, and energy from which the remaining intervals
can still reach the terminal target. The projection uses no future prices. This
is part of the controller and can force restoration, so a zero violation count
alone is not evidence that the learned policy understands physical constraints.

## Information and episodes

Each episode contains 48 half-hour intervals. The current interval's price is
assumed observable before the action. That is an idealized information model;
the experiment does not reconstruct actual Australian bidding and settlement rules.
There are no network constraints, forecasts, ancillary services or capital costs.

Whole days are split chronologically: floor(2D/3) training days, then days up to
floor(5D/6) for validation, then test. This avoids training on future rows, consistent
with the rationale in [scikit-learn's time-series evaluation guidance](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
The implementation uses whole-day slices rather than that library class.

## Policies

The rule charges below the training-price 25th percentile, discharges above the
75th percentile, otherwise holds. It is a simple reproducible baseline, not an
optimized rule. Every policy is subject to the same feasibility projection.

The neural model is Double DQN with 5–32–32–3 fully connected layers and ReLU.
Inputs are SoC, train-standardized price, sine/cosine of daily time and remaining
fraction of day. Actions are idle, full charge and full discharge. We use replay
capacity 20,000, batch size 64, Adam at 0.001, discount 0.99, Smooth L1 loss, gradient
norm limit 5, and a target update every 5 episodes. Learning occurs every other
interval after the buffer fills. Epsilon falls from 1 to 0.05 over the first 80%
of training. Rewards are scaled by training price standard deviation × power × dt.

Checkpoints are evaluated every 10 episodes (and at the final episode) on the
validation days. Validation total net return chooses the checkpoint separately
for each seed. Test performance is reported for every seed. Gamma below one means
the training objective is discounted, while validation/test report undiscounted
cash flows; they are not mathematically identical objectives.

The oracle solves a daily mixed-integer program with all realized daily prices.
Continuous charge/discharge powers, stored energy and binary charge mode prevent
simultaneous charging/discharging even at negative prices. Energy and terminal
constraints match the simulator. It uses [SciPy milp / HiGHS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html),
with no commercial solver. Non-converged solves are errors, not labeled optima.

## Evidence and reproducibility

`artifacts/manifest.json` records package versions, configuration and CSV hashes.
Fingerprints canonicalize timestamps to ISO seconds and prices to eight decimal
places before hashing LF-separated CSV. This ignores sub-nanocent floating-point
round-trip differences while detecting economically meaningful price changes.
The default generator seed is 2026; the training seeds are 7, 19 and 42. JSON files
contain portable network weights and validation history. No pickle is loaded.
Matching versions and CPU execution are recommended; numeric libraries can still
cause small cross-platform differences. The recorded results came from Python
3.11 on Windows. The [first GitHub Actions run](https://github.com/Matt1919/bess-dispatch-lab/actions/runs/47584842281)
also passed clean dependency installation, all 12 tests and the benchmark on Ubuntu / Python 3.11.

The test suite checks physical invariants, flat/negative-price behavior, oracle
dominance over a feasible baseline, data validation, future-data isolation of
rule thresholds, bundled artifact replay and Streamlit interactions.
UI tests use [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest);
these are functional tests, not browser pixel screenshots.
