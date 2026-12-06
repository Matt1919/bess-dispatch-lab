"""Transparent lifetime cash-flow scenarios; not a trading or investment forecast."""
from dataclasses import asdict, dataclass
import math
import numpy as np
import pandas as pd
from .core import Battery


@dataclass(frozen=True)
class Costs:
    # GenCost 2024-25 table B.5, 2024 four-hour reference: 274 + 149 AUD/kWh.
    # BOP 149 AUD/kWh x 4 h = 596 AUD/kW. Other values are scenario assumptions.
    pack_aud_kwh: float = 274.0
    balance_of_plant_aud_kw: float = 596.0
    site_connection_aud: float = 0.0
    fixed_om_fraction: float = 0.01  # excludes augmentation/replacement
    variable_om_aud_mwh: float = 0.5  # AC import + export throughput
    project_years: int = 15
    discount_rate: float = 0.08
    availability: float = 0.97
    calendar_fade: float = 0.01  # absolute SoH/year
    cycle_life_efc: float = 6000.0  # EFC to the chosen replacement threshold
    replacement_soh: float = 0.8
    replacement_pack_fraction: float = 0.7
    decommission_fraction: float = 0.02
    salvage_fraction: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Costs must be finite")
        if any(v < 0 for v in asdict(self).values()):
            raise ValueError("Costs and rates must be nonnegative")
        if isinstance(self.project_years, bool) or int(self.project_years) != self.project_years or not 1 <= self.project_years <= 40:
            raise ValueError("Project life must be 1–40 whole years")
        if not 0 < self.replacement_soh < 1 or self.cycle_life_efc <= 0:
            raise ValueError("Invalid replacement threshold or cycle life")
        if not 0 <= self.availability <= 1 or not 0 <= self.calendar_fade < 1:
            raise ValueError("Invalid availability or calendar fade")


def capital_cost(costs=Costs(), battery=Battery()):
    pack = costs.pack_aud_kwh*battery.capacity_mwh*1000
    bop = costs.balance_of_plant_aud_kw*battery.power_mw*1000
    return pack+bop+costs.site_connection_aud


def project_cashflows(annual_revenue, annual_throughput, annual_efc, costs=Costs(), battery=Battery()):
    """Repeat one annual market scenario. Scale dispatch value by availability/SoH.

    This is an accounting approximation, not redispatch of an aging battery.
    Gross revenue already includes electricity bought, sold and physical losses.
    The dispatcher's 1.1 AUD/MWh wear proxy is NOT deducted again here.
    """
    if not np.isfinite([annual_revenue, annual_throughput, annual_efc]).all():
        raise ValueError("Annual inputs must be finite")
    if annual_throughput < 0 or annual_efc < 0:
        raise ValueError("Throughput and cycles cannot be negative")
    c, capex = costs, capital_cost(costs, battery)
    pack = c.pack_aud_kwh*battery.capacity_mwh*1000
    rows, soh = [], 1.0
    for year in range(1, int(c.project_years)+1):
        replacement = 0.0
        replaced = soh <= c.replacement_soh+1e-12
        if replaced:
            replacement = pack*c.replacement_pack_fraction
            soh = 1.0
        # Solve fade = calendar + k * annual_EFC * availability * mean(SoH).
        k = (1-c.replacement_soh)/c.cycle_life_efc
        fade = (c.calendar_fade+k*annual_efc*c.availability*soh)/(1+0.5*k*annual_efc*c.availability)
        end_soh = max(0.0, soh-fade)
        service = c.availability*(soh+end_soh)/2
        revenue = annual_revenue*service
        variable = annual_throughput*service*c.variable_om_aud_mwh
        fixed = capex*c.fixed_om_fraction
        terminal = capex*(c.salvage_fraction-c.decommission_fraction) if year == c.project_years else 0.0
        operating = revenue-variable-fixed
        cash_end = operating+terminal
        discounted = cash_end/(1+c.discount_rate)**year-replacement/(1+c.discount_rate)**(year-1)
        rows.append(dict(year=year, soh_start=soh, soh_end=end_soh, service_factor=service,
                         revenue_aud=revenue, throughput_mwh=annual_throughput*service,
                         efc=annual_efc*service, fixed_om_aud=fixed, variable_om_aud=variable,
                         replaced=bool(replaced),
                         replacement_start_aud=replacement, operating_cash_aud=operating,
                         terminal_net_aud=terminal, cash_end_aud=cash_end, discounted_net_aud=discounted))
        soh = end_soh
    flows = pd.DataFrame(rows)
    npv = float(-capex+flows.discounted_net_aud.sum())
    annuity = sum((1+c.discount_rate)**(-t) for t in range(1, int(c.project_years)+1))
    discounted_gross = sum(row.revenue_aud/(1+c.discount_rate)**row.year for row in flows.itertuples())
    summary = dict(initial_capex_aud=capex, npv_aud=npv,
                   equivalent_annual_value_aud=npv/annuity,
                   first_year_operating_cash_aud=float(flows.operating_cash_aud.iloc[0]),
                   total_replacement_aud=float(flows.replacement_start_aud.sum()),
                   replacement_count=int(flows.replaced.sum()),
                   final_soh=float(flows.soh_end.iloc[-1]),
                   required_extra_annual_revenue_aud=max(0.0, -npv/annuity),
                   break_even_gross_multiplier=1-npv/discounted_gross if discounted_gross > 0 else np.nan)
    return summary, flows


def evaluate_economics(annual, costs=Costs()):
    """Separate repeated-year stress scenarios plus an equal-year mean scenario."""
    rows = []
    for name, group in annual.groupby("strategy", sort=False):
        scenarios = [(str(int(r.year)), r.revenue_aud, r.throughput_mwh, r.efc) for r in group.itertuples()]
        scenarios.append(("Mean of test years", group.revenue_aud.mean(), group.throughput_mwh.mean(), group.efc.mean()))
        for scenario, revenue, throughput, efc in scenarios:
            summary, _ = project_cashflows(revenue, throughput, efc, costs)
            rows.append(dict(strategy=name, market_scenario=scenario, **summary))
    return pd.DataFrame(rows)
