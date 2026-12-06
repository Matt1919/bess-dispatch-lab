"""Inspect the recorded real-market replay without retraining inside a UI rerun."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from .core import summarize

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data
def load_results(version):
    output = ROOT/"artifacts"/"real"
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    logs = pd.read_csv(output/"dispatch.csv.gz", parse_dates=["timestamp"])
    forecasts = pd.read_csv(output/"forecast_trace.csv", parse_dates=["timestamp"])
    scores = pd.read_csv(output/"forecast_metrics.csv")
    return manifest, logs, forecasts, scores


def render():
    mode = st.sidebar.radio("Real-data mode", ["Recorded benchmark", "Run an interactive experiment", "Multi-year validation & costs"])
    if mode == "Multi-year validation & costs":
        from .multiyear_ui import render as render_multiyear
        render_multiyear()
        return
    if mode == "Run an interactive experiment":
        from .experiment_ui import render as render_experiment
        render_experiment()
        return
    manifest_path = ROOT/"artifacts"/"real"/"manifest.json"
    if not manifest_path.exists():
        st.info("Real-market results are not installed. See the README real-data reproduction command.")
        st.stop()
    manifest, logs, forecasts, scores = load_results(manifest_path.stat().st_mtime_ns)
    st.info("AEMO NSW1 · 2025 historical prices · held-out replay: 1 November–31 December. "
            "Controllers use completed price blocks; current settlement prices are hidden until after each decision.")
    st.caption("40 MWh / 10 MW · 95% one-way efficiency · daily start/end SoC 50% · 30-minute constant-power decisions")
    st.markdown("Data: [Australian Energy Market Operator (AEMO)](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data). "
                "Five-minute RRP averaged into half-hour control blocks; fixed AEST (UTC+10).")
    dates = [str(d) for d in sorted(logs.timestamp.dt.date.unique())]
    window = st.sidebar.selectbox("Real-data test window", ["All test days"]+dates)
    selected = logs if window == "All test days" else logs[logs.timestamp.dt.date.astype(str) == window]
    metrics = summarize(selected)
    options = metrics.strategy.tolist()
    strategy = st.selectbox("Inspect real-data strategy", options,
                            index=options.index("Ridge forecast MPC") if "Ridge forecast MPC" in options else 1)
    row = metrics[metrics.strategy == strategy].iloc[0]
    cols = st.columns(4)
    cols[0].metric("Net operating value", f"AUD {row.net_aud:,.0f}")
    cols[1].metric("Throughput cost", f"AUD {row.degradation_aud:,.0f}")
    cols[2].metric("SoC range", f"{row.min_soc:.0%} – {row.max_soc:.0%}")
    cols[3].metric("Max daily terminal error", f"{row.max_terminal_error_mwh:.2e} MWh")
    compare, price, dispatch, method = st.tabs(["Real-market comparison", "Forecast quality", "Real dispatch traces", "Assumptions"])
    with compare:
        chart = metrics.copy()
        chart["Information"] = chart.strategy.map(lambda x: "Future prices (upper bound)" if "foresight" in x else "Historical information only")
        fig = px.bar(chart, y="strategy", x="net_aud", orientation="h", color="Information",
                     color_discrete_map={"Future prices (upper bound)": "#DBA450", "Historical information only": "#087F8C"},
                     labels={"net_aud": "Net operating value (AUD)", "strategy": "Policy"}, height=550)
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, legend={"orientation": "h", "y": 1.08})
        st.plotly_chart(fig, width="stretch")
        st.dataframe(metrics.round(4), width="stretch", hide_index=True)
        st.caption("Real DQN: same 5-input architecture, retrained on past NSW data. Frozen synthetic DQN: original v0.1 weights, "
                   "now supplied the previous completed price. MPC: forecast to day-end, reoptimized each half hour. "
                   "All seeds are retained. These are simulated dispatch values, not actual trading profits.")
    with price:
        st.dataframe(scores.round(3), hide_index=True, width="stretch")
        st.caption("MAE/RMSE units: AUD/MWh. Full-horizon scores use 48-step forecast origins whose targets remain inside the test set. "
                   "First-step scores use those same origins. Model selection uses validation MAE, never test profit.")
        selected_forecasts = forecasts if window == "All test days" else forecasts[forecasts.timestamp.dt.date.astype(str) == window]
        st.plotly_chart(px.line(selected_forecasts, x="timestamp", y=["price_aud_mwh", "ridge_next_price", "seasonal_next_price"],
                               labels={"value": "AUD/MWh", "timestamp": "Control interval start (AEST)"}), width="stretch")
    with dispatch:
        chosen = selected[selected.strategy == strategy].copy()
        chosen["interval_end"] = chosen.timestamp+pd.Timedelta(minutes=30)
        for field, label in [("grid_mw", "Grid power (MW; positive = charge)"), ("soc", "State of charge")]:
            fig = px.line(chosen, x="interval_end" if field == "soc" else "timestamp", y=field, title=label)
            if field == "soc":
                fig.add_hline(y=0.2, line_dash="dash")
                fig.add_hline(y=0.8, line_dash="dash")
            st.plotly_chart(fig, width="stretch")
    with method:
        st.markdown("""
**Fixed split.** January 1–7 is lag warm-up; January 8–August 31 trains DQN.
Forecast training uses January–August history, with all training targets before September.
September–October selects forecast regularization and DQN checkpoints. November–December is held out.

**Information.** DQN and the price rule see the previous completed half-hour price.
Forecasts use past prices and known calendar features. MPC sees the resulting forecast trajectory.
These compare controller pipelines with different feature representations, not identical-input learning algorithms.
Only the oracle sees future realized prices.

**Forecasting.** Direct 48-step ridge regression on asinh-transformed prices; alpha is selected
from 1, 10 and 100 by validation MAE. A previous-day seasonal forecast is included as a second MPC baseline.
Models remain fixed during testing; forecasts update with newly observed past prices.

**Limits.** Final/revised historical RRP does not reconstruct publication delays or original price vintages.
The replay assumes each completed block is available at the next decision. It omits actual bidding,
dispatch instructions, network constraints, fees, FCAS, capital costs and detailed degradation.
A single region/year cannot establish general market performance. Negative values are retained.
""")
    st.download_button("Download real-data policy metrics", metrics.to_csv(index=False).encode(), "nsw_policy_metrics.csv", "text/csv")
    st.download_button("Download selected real-data dispatch", selected.to_csv(index=False).encode(), "nsw_dispatch.csv", "text/csv")
