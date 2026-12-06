"""Interactive benchmark; works without PyTorch or a prior notebook run."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from besslab.core import Battery, synthetic_prices, split_prices, summarize
from besslab.benchmark import evaluate

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="BESS Dispatch Lab", page_icon="⚡", layout="wide")
st.title("BESS Dispatch Lab")
st.caption("Battery storage · reproducible control experiments · transparent evaluation")
source = st.sidebar.radio("Price source", ["AEMO NSW real prices", "Built-in synthetic example", "Upload your CSV"])
if source == "AEMO NSW real prices":
    from besslab.real_ui import render
    render()
    st.stop()
st.info("Synthetic/custom-data sandbox. Current interval price is assumed known before dispatch. "
        "For a causal real-price comparison, select AEMO NSW real prices.")
upload = None
if source == "Upload your CSV":
    upload = st.sidebar.file_uploader("Half-hourly prices: timestamp, price_aud_mwh", type="csv")
    st.sidebar.caption("At least 12 complete days; fixed timezone, no gaps. Data remain in this local session.")
    if upload is None:
        st.info("Upload a price CSV to compare the rule policy with the optimization upper bound.")
        st.stop()

with st.sidebar.expander("Battery parameters", expanded=True):
    capacity = st.number_input("Energy capacity (MWh)", 10.0, 200.0, 40.0, 5.0)
    power = st.number_input("Grid power limit (MW)", 1.0, 50.0, 10.0, 1.0)
    efficiency = st.slider("One-way efficiency", 0.75, 1.0, 0.95, 0.01)
    degradation = st.number_input("Throughput cost (AUD/MWh at grid)", 0.0, 50.0, 1.1, 0.1)
include_oracle = st.sidebar.checkbox("Compute perfect-foresight upper bound", value=True)
battery = Battery(capacity_mwh=capacity, power_mw=power, eta_charge=efficiency,
                  eta_discharge=efficiency, degradation_per_mwh=degradation)


@st.cache_data(show_spinner="Evaluating policies…")
def results(csv_bytes, battery, include_oracle, model_payloads):
    import io
    frame = pd.read_csv(io.BytesIO(csv_bytes)) if csv_bytes is not None else synthetic_prices()
    train, validation, test = split_prices(frame)
    models = [json.loads(payload) for payload in model_payloads]
    logs, metrics = evaluate(train, test, battery, models, include_oracle)
    return train, validation, test, logs, metrics


model_payloads = ()
if upload is None and battery == Battery():
    model_payloads = tuple(p.read_text(encoding="utf-8") for p in sorted((ROOT/"artifacts").glob("dqn_seed_*.json")))
else:
    st.caption("Showing rule/optimization results. Bundled DQN models apply only to the original training data and battery parameters.")
try:
    train, validation, test, logs, metrics = results(
        upload.getvalue() if upload else None, battery, include_oracle, model_payloads)
except (ValueError, RuntimeError, KeyError) as exc:
    st.error(str(exc))
    st.stop()

st.caption(f"Chronological split: {len(train):,} training / {len(validation):,} validation / "
           f"{len(test):,} test intervals. SoC limits: 20–80%; each day starts and ends at 50%.")
if not model_payloads and upload is None and battery == Battery():
    st.warning("No trained DQN artifacts found. Baselines still run; see the README to train the models.")
dates = sorted(logs.timestamp.dt.date.unique())
window = st.sidebar.selectbox("Test window", ["All test days"]+[str(d) for d in dates])
selected = logs if window == "All test days" else logs[logs.timestamp.dt.date.astype(str) == window]
metrics = summarize(selected)
strategy = st.selectbox("Inspect strategy", metrics.strategy.tolist(), index=1)
row = metrics[metrics.strategy == strategy].iloc[0]
cols = st.columns(4)
cols[0].metric("Net operating value", f"AUD {row.net_aud:,.0f}")
cols[1].metric("Degradation proxy", f"AUD {row.degradation_aud:,.0f}")
cols[2].metric("SoC range", f"{row.min_soc:.0%} – {row.max_soc:.0%}")
cols[3].metric("Max daily terminal error", f"{row.max_terminal_error_mwh:.2e} MWh")
comparison, dispatch, method = st.tabs(["Policy comparison", "Dispatch traces", "Method & limits"])
with comparison:
    st.plotly_chart(px.bar(metrics, x="strategy", y="net_aud", color="strategy",
                           color_discrete_sequence=["#B7C5D5", "#7597B3", "#087F8C", "#1598A4", "#60B8BC", "#DBA450"],
                           labels={"strategy": "Policy", "net_aud": "Net operating value (AUD)"}), width="stretch")
    st.dataframe(metrics.round(5), hide_index=True, width="stretch")
    st.caption("The oracle sees all future daily prices and uses continuous power. It is an upper bound, "
               "not a fair deployable competitor. DQN is reported even when the simple rule wins.")
with dispatch:
    chosen = selected[selected.strategy == strategy].copy()
    chosen["interval_end"] = chosen.timestamp + pd.Timedelta(hours=battery.dt_hours)
    for field, title in [("price_aud_mwh", "Price (AUD/MWh)"), ("grid_mw", "Grid power (MW; positive = charge)"),
                         ("soc", "State of charge")]:
        fig = px.line(chosen, x="interval_end" if field == "soc" else "timestamp", y=field, title=title)
        if field == "soc":
            fig.add_hline(y=battery.soc_min, line_dash="dash")
            fig.add_hline(y=battery.soc_max, line_dash="dash")
            fig.update_yaxes(range=[0.1, 0.9])
        st.plotly_chart(fig, width="stretch")
    st.caption("Feasibility projection may override a policy to respect power, SoC and daily terminal energy. "
               "Projection rate includes boundary clipping and mandatory restoration.")
with method:
    st.markdown("""
**Energy balance.** Grid charging stores `eta_charge × power × dt`; discharging removes
`|power| × dt / eta_discharge`. Revenue uses grid-side energy. Throughput cost is a
linear illustrative proxy, not a battery life model.

**Evaluation.** Prices are split chronologically into train/validation/test. The rule's
thresholds and DQN normalization use only training prices. Checkpoints are selected
on validation returns. Test days are held out. Daily cyclic energy removes the benefit
of selling free initial inventory. All DQN seeds are shown.

**Information assumptions.** Rule/DQN observe the current price and time, but not future
prices. Actual settlement prices may be unknown when bids are placed. Forecasting,
bid timing, network constraints, FCAS, capex and real-market validation are future work.

**Origin.** Inspired by the author's energy-storage coursework. This is a new implementation;
teacher templates, assignment solutions, course datasets and original weights are not bundled.
""")
st.download_button("Download selected dispatch CSV", selected.to_csv(index=False).encode(),
                   "bess_dispatch.csv", "text/csv")
st.download_button("Download policy metrics CSV", metrics.to_csv(index=False).encode(),
                   "bess_metrics.csv", "text/csv")
