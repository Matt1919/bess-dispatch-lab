"""Interactive, explicitly submitted real-price counterfactuals."""
from dataclasses import asdict
from datetime import date
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from .core import Battery
from .experiment import run_experiment


def render():
    st.subheader("Run an interactive experiment / 实时计算实验")
    st.write("Choose a date and battery, then run all 11 controllers on bundled AEMO prices. "
             "DQN makes new decisions and MPC solves new schedules; this does not retrain the networks.")
    st.caption("无需上传数据：已附 NSW 2025 电价。修改参数后点击运行，查看新的收益、功率和电量曲线。")
    with st.form("real_experiment"):
        left, right = st.columns(2)
        start = left.date_input("Start date (fixed AEST)", date(2025, 11, 1),
                                min_value=date(2025, 11, 1), max_value=date(2025, 12, 31))
        days = left.number_input("Number of days", 1, 7, 1)
        capacity = left.number_input("Experiment capacity (MWh)", 10.0, 200.0, 40.0, 5.0)
        power = right.number_input("Experiment power (MW)", 1.0, 50.0, 10.0, 1.0)
        efficiency = right.slider("Experiment one-way efficiency", 0.75, 1.0, 0.95, 0.01)
        cost = right.number_input("Experiment throughput cost (AUD/MWh)", 0.0, 50.0, 1.1, 0.1)
        submitted = st.form_submit_button("Run experiment / 运行实验", type="primary")
    battery = Battery(capacity_mwh=capacity, power_mw=power, eta_charge=efficiency,
                      eta_discharge=efficiency, degradation_per_mwh=cost)
    if submitted:
        try:
            with st.spinner("Recomputing DQN decisions and rolling optimization…"):
                logs, metrics = run_experiment(start, days, battery)
            st.session_state["real_experiment_result"] = (str(start), days, battery, logs, metrics)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
    result = st.session_state.get("real_experiment_result")
    if result is None:
        st.info("Click Run experiment to calculate. One day typically takes a few seconds; seven days takes longer.")
        return
    used_start, used_days, used_battery, logs, metrics = result
    st.caption(f"Displayed run: {used_start}, {used_days} day(s) · {used_battery.capacity_mwh:g} MWh / "
               f"{used_battery.power_mw:g} MW · efficiency {used_battery.eta_charge:.0%} · "
               f"throughput cost AUD {used_battery.degradation_per_mwh:g}/MWh. "
               "Changing the form takes effect only when Run is clicked.")
    if used_battery != Battery():
        st.warning("DQN weights were trained for 40 MWh / 10 MW, 95% efficiency and AUD 1.1/MWh cost. "
                   "This is transfer to a different battery, not a newly trained or validated policy.")
    st.caption("Historical simulation · same daily 50% terminal SoC for every policy · "
               "all three DQN seeds shown · arbitrary date selection is exploratory, not a new benchmark.")
    st.plotly_chart(px.bar(metrics, x="net_aud", y="strategy", orientation="h", height=500,
                           labels={"net_aud": "Simulated net value (AUD)", "strategy": "Controller"}), width="stretch")
    st.dataframe(metrics.round(4), hide_index=True, width="stretch")
    selected = st.selectbox("Inspect experiment strategy", metrics.strategy.tolist(),
                            index=metrics.strategy.tolist().index("Ridge forecast MPC"))
    chosen = logs[logs.strategy == selected].copy()
    chosen["interval_end"] = chosen.timestamp + pd.Timedelta(minutes=30)
    for field, title in [("price_aud_mwh", "Realized price (AUD/MWh)"),
                         ("grid_mw", "Grid power (MW; positive = charge)"), ("soc", "State of charge")]:
        fig = px.line(chosen, x="interval_end" if field == "soc" else "timestamp", y=field, title=title)
        if field == "soc":
            fig.add_hline(y=used_battery.soc_min, line_dash="dash")
            fig.add_hline(y=used_battery.soc_max, line_dash="dash")
        st.plotly_chart(fig, width="stretch")
    st.download_button("Download experiment dispatch", logs.to_csv(index=False).encode(), "experiment_dispatch.csv", "text/csv")
    st.download_button("Download experiment metrics", metrics.to_csv(index=False).encode(), "experiment_metrics.csv", "text/csv")
    settings = dict(start=used_start, days=used_days, battery=asdict(used_battery),
                    models="Frozen bundled v0.2 weights; no retraining", source="AEMO NSW1 2025")
    st.download_button("Download experiment settings", json.dumps(settings, indent=2).encode(), "experiment_settings.json", "application/json")
