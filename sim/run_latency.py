import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.experiments import load_k, mean_ci, run_many
from sim.flow import FlowParams
from strategies.avellaneda_stoikov import AvellanedaStoikov


def col(rs, key):
    return np.array([r[key] for r in rs])


def main(n_events: int = 50_000, n_seeds: int = 20) -> None:
    k = load_k()
    seeds = list(range(101, 101 + n_seeds))
    sigmas = [0.5, 1.0, 2.0]
    dts = [0.1, 0.25, 0.5, 1.0, 2.0]
    results = {}
    for dt in dts:
        cfg = {f"s{s}": (AvellanedaStoikov(gamma=0.05, sigma=s, k=k, horizon=10.0),
                         FlowParams(sigma=s)) for s in sigmas}
        grouped = run_many(cfg, seeds, n_events, requote_dt=dt)
        for s in sigmas:
            results[(s, dt)] = grouped[f"s{s}"]

    print(f"A-S gamma = 0.05, k = {k:.3f}, requote interval swept (time units)")
    print(f"{'sigma':>6}{'dt':>6}{'PnL':>16}{'spread PnL':>16}{'inv+adv PnL':>16}{'fills':>8}{'Sharpe':>8}")
    for s in sigmas:
        for dt in dts:
            rs = results[(s, dt)]
            row = [mean_ci(col(rs, key)) for key in ("pnl", "spread_pnl", "inventory_pnl")]
            print(f"{s:>6}{dt:>6}" + "".join(f"{m:>10.0f}±{c:<5.0f}" for m, c in row)
                  + f"{col(rs, 'fills').mean():>8.0f}{col(rs, 'sharpe').mean():>8.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for s in sigmas:
        for panel, key in ((ax[0], "pnl"), (ax[1], "inventory_pnl")):
            stats = [mean_ci(col(results[(s, dt)], key)) for dt in dts]
            panel.errorbar(dts, [m for m, _ in stats], yerr=[c for _, c in stats],
                           marker="o", capsize=3, label=f"sigma = {s}")
    for panel, title in ((ax[0], "PnL"), (ax[1], "inventory + adverse-selection PnL")):
        panel.set_xscale("log")
        panel.set_xlabel("requote interval (time units, log scale)")
        panel.set_title(title)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig("docs/latency_sweep.png", dpi=120)
    print("saved docs/latency_sweep.png")


if __name__ == "__main__":
    main()