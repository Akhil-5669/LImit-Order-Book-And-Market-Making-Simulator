from __future__ import annotations
import numpy as np

from analytics.experiments import run_many
from sim.flow import FlowParams
from strategies.baseline import FixedSpread

DEFAULT_DISTANCES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


def fit_k(params: FlowParams, n_events: int = 40_000, n_seeds: int = 6,
          distances: list[float] = DEFAULT_DISTANCES) -> dict:
    """Fit fill rate = A * exp(-k * distance) for the given flow parameters."""
    configs = {f"d{d}": (FixedSpread(half_spread=d), params) for d in distances}
    grouped = run_many(configs, list(range(1, n_seeds + 1)), n_events, max_inventory=10**6)

    dist, rate = [], []
    for d in distances:
        rs = grouped[f"d{d}"]
        x = float(np.mean([r["avg_spread"] for r in rs])) / 2
        y = float(np.mean([r["fill_rate"] for r in rs])) / 2
        if y > 0:
            dist.append(x)
            rate.append(y)
    if len(dist) < 3:
        return {"k": float("nan"), "A": float("nan"), "r2": float("nan")}

    log_rate = np.log(rate)
    slope, intercept = np.polyfit(dist, log_rate, 1)
    resid = log_rate - (intercept + slope * np.array(dist))
    tot = float(np.sum((log_rate - log_rate.mean()) ** 2))
    r2 = 1 - float(np.sum(resid ** 2)) / tot if tot > 0 else float("nan")
    return {"k": -float(slope), "A": float(np.exp(intercept)), "r2": r2}