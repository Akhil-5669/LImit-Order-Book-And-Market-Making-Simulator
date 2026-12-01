from __future__ import annotations
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analytics.pnl import block_stats, decompose
from sim.mm_engine import simulate_with_mm

CALIBRATION_FILE = Path("docs/calibration.json")


def load_k(default: float = 1.5) -> float:
    """Use the calibrated k if run_calibrate_k has been run, else the default."""
    try:
        return float(json.loads(CALIBRATION_FILE.read_text())["k"])
    except (OSError, KeyError, ValueError):
        return default


def run_job(job: tuple) -> dict:
    """Top-level function so multiprocessing can pickle it (needed on Windows)."""
    name, strategy, params, seed, n_events, kwargs = job
    res = simulate_with_mm(strategy, n_events, params, seed, **kwargs)
    d = decompose(res)
    sd, sharpe = block_stats(res.equity)
    duration = res.t[-1] - res.t[0]
    return {
        "name": name, "seed": seed,
        "pnl": d["total"], "spread_pnl": d["spread_pnl"], "inventory_pnl": d["inventory_pnl"],
        "mean_abs_inv": float(np.mean(np.abs(res.inventory))),
        "max_abs_inv": float(np.max(np.abs(res.inventory))),
        "fills": res.n_fills, "fill_rate": res.n_fills / duration,
        "avg_spread": res.avg_quoted_spread,
        "pnl_std": sd, "sharpe": sharpe,
    }


def run_many(configs: dict, seeds: list[int], n_events: int = 50_000, **kwargs) -> dict:
    """configs: name -> (strategy, FlowParams). Returns name -> list of result dicts."""
    jobs = [(name, strat, params, seed, n_events, kwargs)
            for name, (strat, params) in configs.items() for seed in seeds]
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(run_job, jobs, chunksize=1))
    grouped: dict = {name: [] for name in configs}
    for r in out:
        grouped[r["name"]].append(r)
    return grouped


def mean_ci(values) -> tuple[float, float]:
    """Mean and 95% half-width (normal approximation)."""
    v = np.asarray(values, dtype=float)
    se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
    return float(v.mean()), 1.96 * se


def paired_ci(a, b) -> tuple[float, float]:
    return mean_ci(np.asarray(a, float) - np.asarray(b, float))


def print_summary(grouped: dict) -> None:
    cols = [("pnl", "PnL"), ("spread_pnl", "spread PnL"), ("inventory_pnl", "inv PnL"),
            ("mean_abs_inv", "mean|inv|"), ("avg_spread", "quoted sprd"), ("sharpe", "Sharpe")]
    print(f"{'config':<14}" + "".join(f"{label:>17}" for _, label in cols))
    for name, rs in grouped.items():
        cells = []
        for key, _ in cols:
            m, ci = mean_ci([r[key] for r in rs])
            cells.append(f"{m:.1f}±{ci:.1f}")
        print(f"{name:<14}" + "".join(f"{c:>17}" for c in cells))