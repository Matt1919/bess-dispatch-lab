# NSW1 2025 price extract

Source: **Australian Energy Market Operator (AEMO)**, public aggregated price and demand.
See [data permissions and transformation details](../../DATA_LICENSE.md).

Rebuild with `python -m besslab.aemo --year 2025 --region NSW1` from the repository root.

- 105,120 source five-minute RRP observations, covering all 365 days.
- 17,520 half-hour control blocks, each the arithmetic mean of exactly six prices.
- Timestamps are interval starts in fixed AEST, without daylight-saving transitions.
- Duplicate, missing, reordered, wrong-region and nonfinite input rows fail validation.
- Raw source files are not in Git; `provenance.json` records their URLs and hashes.
- The fixed replay assumes constant battery power within each half hour. This does
  not claim to model the NEM as a 30-minute settlement market.
