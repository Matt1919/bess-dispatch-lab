# Release verification

## Interactive experiment update

- On-demand 1–7 day experiments recompute all 11 controllers with editable battery parameters.
- Default settings reproduce the saved benchmark day; changed settings preserve physical constraints and label DQN transfer.
- The interface retains the last submitted settings with its results; exploratory runs do not overwrite benchmark artifacts.
- All 25 local tests passed, including actual form submission through Streamlit AppTest.
- The live local Chrome interface was exercised and its preview saved.
- A plain-language Chinese guide explains installation, data acquisition and the limits of CSV upload.

## v0.2 real-market release

- Official AEMO NSW1 2025 source files validated and attributed; transformations and raw hashes recorded.
- Forecast-driven MPC, seasonal MPC, three retrained DQN seeds and three frozen original policies evaluated on the fixed test period.
- Current/future-price exclusion, physical accounting and artifact replay covered by tests.
- All 21 local tests passed; real-data browser views inspected.
- The [current GitHub workflow status](https://github.com/Matt1919/bess-dispatch-lab/actions/workflows/checks.yml) reports Linux installation, tests, synthetic benchmark and full real-market replay.
- Real trading, publication-vintage reconstruction and multi-year generalization remain outside this release.

## v0.1 release checklist

- [x] Core physics and constraints tested, including round-trip loss and negative prices.
- [x] Three seeds trained, validation checkpoint selection recorded, test logs exported.
- [x] Bundled inference replay matches recorded metrics.
- [x] Streamlit defaults, battery changes and date filtering exercised.
- [x] Actual local Chromium rendering inspected and preview saved.
- [x] English/Chinese README, method, model card, MIT license and dependencies included.
- [x] Synthetic-data origin and current-price information assumption stated.
- [x] Public file set excludes coursework data/templates and personal identifiers.
- [x] Publish the reviewed file set to [Matt1919/bess-dispatch-lab](https://github.com/Matt1919/bess-dispatch-lab).
- [x] Verify [the first remote CI run](https://github.com/Matt1919/bess-dispatch-lab/actions/runs/47584842281): clean dependency installation, 12 tests, and benchmark completed successfully on Ubuntu / Python 3.11.
- [ ] Validate against a documented, licensed real-market dataset in a later release.

Suggested repository description:

> Reproducible battery dispatch benchmark: Double DQN, rule baseline and MILP upper bound, with a Streamlit demo and explicit energy constraints.

Suggested topics: `battery-storage`, `power-systems`, `reinforcement-learning`,
`energy-market`, `optimization`, `streamlit`, `python`.
