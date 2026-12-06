"""Export cost and sensitivity scenarios from completed walk-forward folds."""
from dataclasses import asdict, replace
import json
import pandas as pd
from .economics import Costs, evaluate_economics
from .multiyear import OUT, YEARS


def main():
    annual = pd.concat([pd.read_csv(OUT/str(y)/"annual.csv") for y in YEARS], ignore_index=True)
    annual.to_csv(OUT/"annual.csv", index=False)
    costs = Costs()
    evaluate_economics(annual, costs).to_csv(OUT/"economics.csv", index=False)
    rows = []
    for capex_factor in (0.6, 1.0, 1.4):
        for rate in (0.04, 0.08, 0.12):
            scenario = replace(costs, pack_aud_kwh=costs.pack_aud_kwh*capex_factor,
                               balance_of_plant_aud_kw=costs.balance_of_plant_aud_kw*capex_factor,
                               discount_rate=rate)
            report = evaluate_economics(annual, scenario)
            report = report[report.market_scenario == "Mean of test years"].copy()
            report["capex_factor"] = capex_factor
            report["discount_rate"] = rate
            rows.append(report)
    pd.concat(rows, ignore_index=True).to_csv(OUT/"cost_sensitivity.csv", index=False)
    metadata = dict(defaults=asdict(costs),
                    capex_source="CSIRO GenCost 2024-25 Final, Table B.5, 2024 four-hour reference; not a current site quote",
                    capex_source_url="https://www.csiro.au/-/media/Energy/GenCost/GenCost2024-25Final_20250626-2.pdf",
                    other_parameters="Illustrative analyst assumptions, not manufacturer warranty or sourced point estimates",
                    dispatch_battery="40 MWh nameplate / 10 MW; 20-80% SoC, hence 24 MWh usable",
                    cashflow_basis="Gross electricity revenue, excluding legacy throughput wear proxy",
                    lifetime_revenue="Repeat mean annual or individual historical-year scenario without escalation; no inflation adjustment",
                    aging_model="Linear calendar + EFC fade; annual mean SoH and availability scale revenue/throughput, no aging redispatch",
                    replacement="At start of next year after SoH reaches threshold; pack only; no replacement after project ends",
                    omissions=["FCAS/capacity revenues", "Tax/debt", "Bid timing and network charges", "Real site quotations", "Intrayear replacement and outage timing"])
    (OUT/"cost_assumptions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(annual[["year", "strategy", "net_aud", "worst_day_aud", "top5_positive_day_share"]].round(3).to_string(index=False))
    economic = evaluate_economics(annual, costs)
    print(economic[economic.market_scenario == "Mean of test years"][["strategy", "npv_aud", "equivalent_annual_value_aud"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
