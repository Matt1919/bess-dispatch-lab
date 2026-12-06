"""Walk-forward results, downside diagnostics, and editable lifecycle economics."""
from dataclasses import asdict
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from .economics import Costs, capital_cost, evaluate_economics, project_cashflows
from .multiyear import OUT, YEARS


@st.cache_data
def load_results(version):
    def combine(name):
        return pd.concat([pd.read_csv(OUT/str(y)/name) for y in YEARS], ignore_index=True)
    return combine("annual.csv"), combine("daily.csv"), combine("paired_comparison.csv"), combine("forecast_scores.csv")


def render():
    st.subheader("Multi-year validation & costs / 多年份验证与成本")
    paths = [OUT/str(y)/"manifest.json" for y in YEARS]
    if not all(p.exists() for p in paths):
        st.info("Run python -m besslab.multiyear --train to generate all three folds.")
        return
    annual, daily, paired, forecasts = load_results(tuple(p.stat().st_mtime_ns for p in paths))
    st.info("Test years: 2023, 2024, 2025 · NSW · 1,096 complete days. "
            "Each test year uses models trained/selected only on the prior year. No model refitting within a test year.")
    st.caption("前一年 1–8 月训练，9–12 月选模型，下一整年测试。全部 DQN 种子保留；历史电价是最终修订值。")
    compare, risks, money = st.tabs(["Annual results / 年度结果", "Reliability / 稳定性", "Battery costs / 电池成本"])
    with compare:
        selected = st.multiselect("Compare controllers", annual.strategy.unique().tolist(),
                                   default=["Lagged-price rule", "Walk-forward DQN seed 7", "Walk-forward DQN seed 19",
                                            "Walk-forward DQN seed 42", "Ridge forecast MPC", "Seasonal forecast MPC"])
        st.plotly_chart(px.bar(annual[annual.strategy.isin(selected)], x="year", y="net_aud", color="strategy",
                               barmode="group", labels={"net_aud": "Dispatch score (AUD)", "year": "Held-out year"}), width="stretch")
        st.dataframe(annual[["year", "strategy", "revenue_aud", "net_aud", "efc", "projection_rate"]].round(3), hide_index=True)
        st.caption("Revenue = electricity sales minus purchases, including physical efficiency losses. Dispatch score additionally "
                   "deducts the original AUD 1.1/MWh throughput proxy. Neither is lifetime profit. "
                   "Perfect foresight is a noncausal upper bound; frozen synthetic models are retrospective references.")
        st.dataframe(forecasts.round(3), hide_index=True)
    with risks:
        st.dataframe(annual[["year", "strategy", "positive_day_fraction", "worst_day_aud", "worst_month_aud",
                             "max_drawdown_aud", "top5_positive_day_share"]].round(3), hide_index=True)
        st.caption("Top-five share: fraction of all positive daily dispatch scores contributed by the five best days. "
                   "Drawdown: maximum decline from a previous peak in cumulative dispatch score, starting at zero.")
        st.dataframe(paired.round(3), hide_index=True)
        st.caption("Paired differences versus the rule use a 7-day circular block bootstrap (2,000 resamples). "
                   "Intervals are exploratory, assume local stationarity and do not prove future performance. "
                   "DQN mean averages the three seeds; it is not an ensemble controller.")
        st.download_button("Download daily multi-year audit", daily.to_csv(index=False).encode(), "multiyear_daily.csv", "text/csv")
    with money:
        st.write("Test whether energy-arbitrage cash flow can cover building and operating the battery. "
                 "These are editable scenarios, not a supplier quote or future market forecast.")
        with st.form("lifecycle_costs"):
            left, right = st.columns(2)
            pack = left.number_input("Battery pack (AUD/kWh)", 0.0, 1500.0, 274.0)
            bop = right.number_input("Balance of plant (AUD/kW)", 0.0, 5000.0, 596.0)
            site = left.number_input("Additional site/connection cost (AUD)", 0.0, 50000000.0, 0.0, 100000.0)
            fixed = right.number_input("Annual fixed O&M (% initial capex; excludes replacement)", 0.0, 10.0, 1.0, 0.1)
            variable = left.number_input("Variable O&M (AUD/MWh AC throughput)", 0.0, 50.0, 0.5, 0.1)
            life = right.number_input("Project life (years)", 1, 40, 15)
            discount = left.slider("Discount rate (%)", 0.0, 20.0, 8.0, 0.5)
            availability = right.slider("Availability (%)", 50.0, 100.0, 97.0, 1.0)
            fade = left.slider("Calendar capacity fade (% points/year)", 0.0, 5.0, 1.0, 0.1)
            cycles = right.number_input("Equivalent full cycles to 80% SoH (cycling only)", 500.0, 20000.0, 6000.0, 500.0)
            replacement = left.slider("Replacement pack cost (% original pack)", 0.0, 150.0, 70.0, 5.0)
            decom = right.slider("End-of-life decommissioning (% initial capex)", 0.0, 10.0, 2.0, 0.5)
            submitted = st.form_submit_button("Recalculate costs / 重新计算成本")
        if submitted:
            st.session_state["lifecycle_cost_parameters"] = Costs(
                pack_aud_kwh=pack, balance_of_plant_aud_kw=bop, site_connection_aud=site,
                fixed_om_fraction=fixed/100, variable_om_aud_mwh=variable, project_years=life,
                discount_rate=discount/100, availability=availability/100, calendar_fade=fade/100,
                cycle_life_efc=cycles, replacement_pack_fraction=replacement/100, decommission_fraction=decom/100)
        costs = st.session_state.get("lifecycle_cost_parameters", Costs())
        scenario = st.selectbox("Repeat market scenario over project life", ["Mean of test years"]+[str(y) for y in YEARS])
        report = evaluate_economics(annual, costs)
        report = report[report.market_scenario == scenario]
        columns = st.columns(2)
        columns[0].metric("Initial capital investment", f"AUD {capital_cost(costs):,.0f}")
        columns[1].metric("Project / discount rate", f"{costs.project_years} years / {costs.discount_rate:.1%}")
        st.caption("Displayed costs are the last submitted assumptions (defaults until first submission). "
                   "No-build reference NPV = zero. Idle in the table means buying the battery and leaving it idle.")
        st.plotly_chart(px.bar(report, x="npv_aud", y="strategy", orientation="h", height=500,
                               labels={"npv_aud": "Scenario net present value (AUD)"}), width="stretch")
        st.dataframe(report.round(3), hide_index=True)
        name = st.selectbox("Inspect lifetime cash flows", report.strategy.tolist())
        subset = annual[annual.strategy == name]
        if scenario != "Mean of test years":
            subset = subset[subset.year == int(scenario)]
        _, flows = project_cashflows(subset.revenue_aud.mean(), subset.throughput_mwh.mean(), subset.efc.mean(), costs)
        st.dataframe(flows.round(4), hide_index=True)
        st.warning("SoH/availability scale gross arbitrage revenue and throughput as an accounting approximation; "
                   "dispatch is NOT rerun with an aging battery. Replacement is checked annually at 80% SoH. "
                   "The old throughput wear proxy is excluded from cash flow to avoid double counting. "
                   "The historical market scenario repeats without revenue growth or inflation adjustment; no FCAS, tax, debt or real bids.")
        st.caption("Capital reference: CSIRO GenCost 2024–25, Table B.5, 2024 four-hour system. "
                   "O&M, fade, cycle life and replacement assumptions are illustrative and editable. "
                   "Nameplate 40 MWh; the operational 20–80% SoC band provides 24 MWh usable energy.")
        st.download_button("Download lifetime cash flows", flows.to_csv(index=False).encode(), "lifetime_cashflows.csv", "text/csv")
        st.download_button("Download cost assumptions", json.dumps(asdict(costs), indent=2).encode(), "cost_assumptions.json", "application/json")
        st.download_button("Download economic comparison", report.to_csv(index=False).encode(), "economic_comparison.csv", "text/csv")
    st.download_button("Download annual validation results", annual.to_csv(index=False).encode(), "annual_validation.csv", "text/csv")
