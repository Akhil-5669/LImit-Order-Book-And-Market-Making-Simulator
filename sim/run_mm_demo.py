import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.flow import FlowParams
from sim.mm_engine import simulate_with_mm
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def summarize(res) -> dict:
    return {
        "pnl": res.equity[-1] - res.equity[0],
        "mean_abs_inv": float(np.mean(np.abs(res.inventory))),
        "max_abs_inv": float(np.max(np.abs(res.inventory))),
        "fills": res.n_fills,
        "pnl_vol": float(np.diff(res.equity[::500]).std()),
    }


def main(n_events: int = 100_000, seeds=(1, 2, 3)) -> None:
    params = FlowParams()
    strategies = {
        "fixed_spread": FixedSpread(half_spread=1.0),
        "avellaneda_stoikov": AvellanedaStoikov(gamma=0.1, sigma=params.sigma,
                                                k=1.5, horizon=10.0),
    }
    runs = {name: [simulate_with_mm(s, n_events, params, seed) for seed in seeds]
            for name, s in strategies.items()}

    print(f"{'strategy':<20}{'PnL':>10}{'mean|inv|':>12}{'max|inv|':>10}"
          f"{'fills':>9}{'pnl_vol':>10}   (mean over {len(seeds)} seeds)")
    for name, rs in runs.items():
        stats = [summarize(r) for r in rs]
        avg = {k: np.mean([s[k] for s in stats]) for k in stats[0]}
        print(f"{name:<20}{avg['pnl']:>10.1f}{avg['mean_abs_inv']:>12.1f}"
              f"{avg['max_abs_inv']:>10.1f}{avg['fills']:>9.0f}{avg['pnl_vol']:>10.1f}")

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for name, rs in runs.items():
        ax[0].plot(rs[0].equity, label=name, lw=0.8)
        ax[1].plot(rs[0].inventory, label=name, lw=0.8)
    ax[0].set_title(f"Equity (cash + inventory at mid), seed {seeds[0]}")
    ax[1].set_title("Inventory")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig("docs/mm_compare.png", dpi=120)
    print("saved docs/mm_compare.png")


if __name__ == "__main__":
    main()