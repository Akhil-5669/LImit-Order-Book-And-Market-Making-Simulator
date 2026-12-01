import sys
from pathlib import Path

# Streamlit puts app/ on the path, not the project root, so add the root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analytics.experiments import load_k
from analytics.plots import plot_heatmap, plot_markout, plot_strategy_compare
from sim.flow import FlowParams
from sim.record import simulate_recorded
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread

st.set_page_config(page_title="LOB & Market-Making Simulator", layout="wide")
st.title("Limit Order Book & Market-Making Simulator")
st.caption("Price-time priority matching engine, background order flow around a latent price, "
           "and an Avellaneda-Stoikov market maker compared with a fixed-spread baseline. "
           "Each run uses one seed, so read the outcomes as illustrations, not statistics.")

k_default = load_k()
with st.sidebar.form("controls"):
    st.header("Parameters")
    gamma = st.select_slider("A-S risk aversion (gamma)",
                             options=[0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0], value=0.05)
    sigma = st.select_slider("Latent price volatility (sigma)",
                             options=[0.25, 0.5, 1.0, 1.5, 2.0], value=0.5)
    informed = st.slider("Informed share of market orders", 0.0, 0.5, 0.0, 0.05)
    requote_dt = st.select_slider("Requote interval (time units)",
                                  options=[0.1, 0.25, 0.5, 1.0, 2.0], value=1.0)
    half = st.slider("Fixed-spread half-spread (ticks)", 0.5, 3.0, 1.0, 0.25)
    k = st.number_input("k (fill decay; default is the calibrated value)",
                        min_value=0.3, max_value=4.0, value=float(round(k_default, 3)), step=0.05)
    n_events = st.select_slider("Events", options=[10_000, 20_000, 30_000, 50_000], value=30_000)
    seed = st.number_input("Seed", min_value=1, max_value=9999, value=7, step=1)
    submitted = st.form_submit_button("Run simulation")


@st.cache_data(show_spinner="Running simulation (roughly 10 to 20 seconds)...")
def run(gamma, sigma, informed, requote_dt, half, k, n_events, seed):
    params = FlowParams(sigma=sigma, informed_frac=informed)
    strategies = {
        "A-S": AvellanedaStoikov(gamma=gamma, sigma=sigma, k=k, horizon=10.0),
        "fixed": FixedSpread(half_spread=half),
    }
    return {name: simulate_recorded(s, n_events, params, seed, requote_dt=requote_dt)
            for name, s in strategies.items()}


key = (gamma, sigma, informed, requote_dt, half, k, n_events, int(seed))
if submitted or "recs" not in st.session_state:
    st.session_state["recs"] = run(*key)
    st.session_state["key"] = key
recs = st.session_state["recs"]
g, s, inf, dt, h, kk, n, sd = st.session_state["key"]
st.caption(f"Showing: gamma={g}, sigma={s}, informed share={inf:.0%}, requote interval={dt}, "
           f"fixed half-spread={h}, k={kk}, {n:,} events, seed {sd}")


def summary(rec):
    inv = rec.inventory
    return {"PnL (ticks)": rec.equity[-1] - rec.equity[0],
            "final inventory": inv[-1],
            "mean |inventory|": np.mean(np.abs(inv)),
            "max |inventory|": np.max(np.abs(inv)),
            "fills": len(rec.fill_idx)}


st.dataframe(pd.DataFrame({name: summary(r) for name, r in recs.items()}).T.round(1))

tab1, tab2, tab3 = st.tabs(["Book heatmap", "Strategy comparison", "Markout"])
with tab1:
    fig = plot_heatmap(recs["A-S"], None, "Order book liquidity, first 8,000 events (A-S market maker)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Red = resting asks, blue = resting bids. Triangles are the market maker's fills.")
with tab2:
    fig = plot_strategy_compare(recs)
    st.pyplot(fig)
    plt.close(fig)
with tab3:
    fig = plot_markout(recs)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Average PnL per share after each fill, measured against the mid at the fill's event "
               "and later. A falling curve is the edge being given back to adverse price moves.")