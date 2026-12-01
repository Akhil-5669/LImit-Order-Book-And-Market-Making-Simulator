import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.experiments import load_k, mean_ci
from analytics.plots import HORIZONS, fill_masks, markout_curve
from sim.flow import FlowParams
from sim.record import simulate_recorded
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread

I20 = HORIZONS.index(20)


def worker(job):
    """Top-level so multiprocessing can pickle it (needed on Windows)."""
    name, strategy, params, seed, n_events = job
    rec = simulate_recorded(strategy, n_events, params, seed, snap_until=0)
    out = {}
    for key, m in fill_masks(rec).items():
        curve, _ = markout_curve(rec, HORIZONS, mask=m)
        out[key] = (curve, int(m.sum()))
    return name, seed, out


def band(arr):
    """Mean and 95% half-width across seeds (axis 0), ignoring NaNs."""
    mean = np.nanmean(arr, axis=0)
    n = np.sum(~np.isnan(arr), axis=0)
    se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    return mean, 1.96 * se


def clean(a):
    a = np.asarray(a, float)
    return a[~np.isnan(a)]


def main(n_events: int = 40_000, n_seeds: int = 20) -> None:
    warnings.simplefilter("ignore", RuntimeWarning)
    params = FlowParams()
    k = load_k()
    seeds = list(range(201, 201 + n_seeds))   # separate from tuning (1-20) and held-out (101-130)
    strategies = {
        "A-S": AvellanedaStoikov(gamma=0.05, sigma=params.sigma, k=k, horizon=10.0),
        "fixed": FixedSpread(half_spread=1.0),
    }
    jobs = [(n, s, params, seed, n_events) for n, s in strategies.items() for seed in seeds]
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(worker, jobs, chunksize=1))

    curves, counts = {}, {}
    for name, seed, out in results:
        for key, (curve, cnt) in out.items():
            curves.setdefault((name, key), []).append(curve)
            counts.setdefault((name, key), []).append(cnt)
    curves = {key: np.array(v) for key, v in curves.items()}

    print(f"k = {k:.3f} | seeds {seeds[0]}-{seeds[-1]} | {n_events:,} events each")
    print("\nMarkout, all fills (ticks/share; mean over seeds ± 95% CI across seeds)")
    for name in strategies:
        m, c = band(curves[(name, "all")])
        print(f"{name:<6} (avg fills per seed: {np.mean(counts[(name, 'all')]):.0f})")
        print("   " + "  ".join(f"h{h}: {a:.2f}±{b:.2f}" for h, a, b in zip(HORIZONS, m, c)))

    print("\nEdge given back by 20 events after a fill (markout h0 minus h20):")
    give = {}
    for name in strategies:
        a = curves[(name, "all")]
        give[name] = a[:, 0] - a[:, I20]
        m, c = mean_ci(clean(give[name]))
        print(f"  {name:<6}{m:>7.3f} ± {c:.3f}   ({m / np.nanmean(a[:, 0]):.0%} of the h0 edge)")
    diff = give["A-S"] - give["fixed"]
    m, c = mean_ci(clean(diff))
    print(f"  A-S minus fixed: {m:.3f} ± {c:.3f}")

    print("\nMarkout by fill type (h0 and h20, ticks/share)")
    for name in strategies:
        for key in ("reducing", "adding"):
            a0, a20 = curves[(name, key)][:, 0], curves[(name, key)][:, I20]
            m0, c0 = mean_ci(clean(a0))
            m20, c20 = mean_ci(clean(a20))
            print(f"  {name:<6}{key:<9} h0 {m0:>5.2f}±{c0:.2f}   h20 {m20:>5.2f}±{c20:.2f}"
                  f"   fills/seed {np.mean(counts[(name, key)]):.0f}")

    colors = {"A-S": "tab:orange", "fixed": "tab:blue"}
    pos = np.arange(len(HORIZONS))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for name in strategies:
        m, c = band(curves[(name, "all")])
        ax[0].errorbar(pos, m, yerr=c, marker="o", capsize=3, color=colors[name], label=name)
        for key, ls in (("reducing", "-"), ("adding", "--")):
            m, c = band(curves[(name, key)])
            ax[1].errorbar(pos, m, yerr=c, marker="o", capsize=2, color=colors[name],
                           ls=ls, label=f"{name} {key}")
    ax[0].set_title(f"Markout, all fills ({n_seeds} seeds, 95% CI across seeds)")
    ax[1].set_title("Markout by fill type")
    for a in ax:
        a.axhline(0, color="grey", lw=0.8)
        a.set_xticks(pos)
        a.set_xticklabels([str(h) for h in HORIZONS])
        a.set_xlabel("events after the fill")
        a.set_ylabel("PnL per share vs mid (ticks)")
        a.legend()
    fig.tight_layout()
    fig.savefig("docs/markout_multiseed.png", dpi=130)
    print("\nsaved docs/markout_multiseed.png")


if __name__ == "__main__":
    main()