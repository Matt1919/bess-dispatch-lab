# Australian electricity data and UNSW access

## Public sources used here

1. [AEMO aggregated price and demand](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data): official monthly regional CSVs. The linked [NEMWeb directory](https://www.nemweb.com.au/Reports/CURRENT/WebData/NEM/PRICEANDDEMAND/) contains the exact NSW1 files used here. No university login was required to download them.
2. [AEMO NEMWeb](https://web.nemweb.com.au/): broader current/archive/MMSDM data for dispatch, demand, prices and other market records. Use this for future extensions, including separately archived predispatch forecasts with issue times.
3. [UNSW CEEM open-source tools](https://www.ceem.unsw.edu.au/open-source-tools): NEMOSIS downloads historical AEMO market data; Nempy models NEM dispatch. These tools are public and do not require UNSW affiliation. This project uses the simpler direct monthly CSV route; it does not claim to implement Nempy or NEMOSIS.

Official supporting material: [five-minute settlement commencement](https://www.aemo.com.au/initiatives/major-programs/past-major-programs/five-minute-settlement)
and [AEMO copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions).
For timestamp convention, AEMO's [2022 ESOO](https://www.aemo.com.au/-/media/files/electricity/nem/planning_and_forecasting/nem_esoo/2022/2022-electricity-statement-of-opportunities.pdf)
defines NEM time as AEST without daylight saving. Source-file interval boundaries
are also checked explicitly by the downloader.

## Does a UNSW electrical-engineering master's identity help?

It is not needed for these public historical wholesale prices. It is useful for
finding expertise and resources: [UNSW Library's datasets guide](https://subjectguides.library.unsw.edu.au/statistics-datasets)
explicitly offers in-depth research consultations to postgraduate students.
CEEM's public tool ecosystem is directly relevant to market/dispatch modelling.

A practical next step is to take this runnable benchmark to a supervisor or a
library consultation, with a specific request for point-in-time predispatch-price
archives, guidance on NEM bid timing, or a known research dataset. That is a
suggested approach, not a claim that any particular restricted dataset is available.
Student status does not itself establish access to confidential industry data or
permission to redistribute university-licensed data. No restricted subscription or
industry entitlement was verified or used in this release.
