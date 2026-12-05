# v0.1 release checklist

- [x] Core physics and constraints tested, including round-trip loss and negative prices.
- [x] Three seeds trained, validation checkpoint selection recorded, test logs exported.
- [x] Bundled inference replay matches recorded metrics.
- [x] Streamlit defaults, battery changes and date filtering exercised.
- [x] Actual local Chromium rendering inspected and preview saved.
- [x] English/Chinese README, method, model card, MIT license and dependencies included.
- [x] Synthetic-data origin and current-price information assumption stated.
- [x] Public file set excludes coursework data/templates and personal identifiers.
- [ ] Create the GitHub repository and push the reviewed file set.
- [ ] Observe the first remote CI run; local success does not prove remote CI success.
- [ ] Validate against a documented, licensed real-market dataset in a later release.

Suggested repository description:

> Reproducible battery dispatch benchmark: Double DQN, rule baseline and MILP upper bound, with a Streamlit demo and explicit energy constraints.

Suggested topics: `battery-storage`, `power-systems`, `reinforcement-learning`,
`energy-market`, `optimization`, `streamlit`, `python`.
