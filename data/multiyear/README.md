# AEMO NSW historical prices, 2022–2024

These are AEMO-authored five-minute final historical RRP transformed into half-hour
constant-power control blocks. Each year folder contains the transformed extract
and `provenance.json` with source URLs, raw-byte SHA-256 hashes and timestamp rules.
The 2025 extract/provenance remains in `data/aemo/` to avoid duplication.

2022/2023 have 17,520 half-hour blocks each; leap-year 2024 has 17,568.
Together with 2025, the four input years contain 420,768 five-minute observations
and 70,128 half-hour blocks. Raw CSV caches are ignored by Git.

All original data are attributed to Australian Energy Market Operator (AEMO).
See [data permissions](../../DATA_LICENSE.md); the code's MIT license does not
relicense AEMO data. No AEMO or UNSW endorsement is implied.
