# Data attribution and permission

Original code is covered by this repository's MIT license. The AEMO-sourced data
and AEMO-derived price columns are **not relicensed as MIT**.

**Data author:** Australian Energy Market Operator (AEMO).
**Product:** Aggregated price and demand, NSW1, complete calendar years 2022–2025.
**Source:** [AEMO product page](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data)
and its linked [NEMWeb monthly-file directory](https://www.nemweb.com.au/Reports/CURRENT/WebData/NEM/PRICEANDDEMAND/).

AEMO's [Copyright Permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions)
give general permission to use publicly available AEMO Material with accurate,
appropriate attribution. The policy excludes confidential documents and material
whose copyright belongs to another commissioning party. This repository uses the
public AEMO price files and identifies AEMO as their author. It is not endorsed by AEMO.

`data/aemo/NSW1_2025_30min.csv` is a transformed extract: six consecutive 5-minute
regional reference prices are averaged into a 30-minute control-block price. The
timestamp is the block start, in fixed AEST (UTC+10). Original timestamps denote
5-minute interval ends. Demand columns are not used. `data/aemo/provenance.json`
records the exact monthly URLs, raw-file SHA-256 digests and retrieval time.

`data/multiyear/2022/`, `2023/` and `2024/` contain the additional annual
extracts and separate provenance records under the same transformation and
permission terms. `artifacts/multiyear/*/dispatch.csv.gz` contains derived price
columns and simulated decisions, not AEMO forecasts or instructions.

Price columns in `artifacts/real/forecast_trace.csv` and `dispatch.csv.gz` derive
from that extract. Forecasts, hypothetical dispatch and evaluation results were
computed by this project; they are not AEMO forecasts or dispatch instructions.

Raw downloads are cached locally and excluded from Git. The download command can
retrieve them again. AEMO can revise historical files; changed hashes require a
new recorded dataset version and a new evaluation rather than silent substitution.

Official source prices may be revised after initial publication. They are not a
point-in-time archive of the prices originally visible to a trading participant.
