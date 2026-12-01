import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.experiments import load_k, mean_ci, paired_ci, print_summary, run_many
from sim.flow import FlowParams
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def col(rs, key):
    return np.array([r[key] for r in rs])


def main(n_events: int = 50_000, n_seeds: int = 30) -> None:
    params = FlowParams()
    k = load_k()
    seeds = list(range(1, n_seeds + 1))
    configs = {"A-S": (AvellanedaStoikov(gamma=0.1, sigma=params.sigma, k=k, horizon=10.0), params)}
    for h in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        configs[f"fixed_{h}"] = (FixedSpread(half_spread=h), params)

    print(f"k = {k:.3f} | {n_seeds} seeds x {n_events:,} events per config\n")
    grouped = run_many(configs, seeds, n_events)
    print_summary(grouped)

    target = col(grouped["A-S"], "avg_spread").mean()
    matched = min((n for n in grouped if n != "A-S"),
                  key=lambda n: abs(col(grouped[n], "avg_spread").mean() - target))
    print(f"\nA-S quotes {target:.2f} ticks wide on average -> matched baseline: {matched} "
          f"({col(grouped[matched], 'avg_spread').mean():.2f} ticks)")

    print(f"\nPaired difference, A-S minus {matched} (mean ± 95% CI over seeds):")
    for key, label in [("pnl", "PnL"), ("spread_pnl", "spread PnL"), ("inventory_pnl", "inventory PnL"),
                       ("mean_abs_inv", "mean |inventory|"), ("pnl_std", "PnL volatility"),
                       ("sharpe", "block Sharpe")]:
        m, ci = paired_ci(col(grouped["A-S"], key), col(grouped[matched], key))
        print(f"  {label:<18}{m:>10.2f} ± {ci:.2f}")

    names = ["A-S", matched]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, color in zip(names, ("tab:orange", "tab:blue")):
        ax[0].scatter(col(grouped[name], "mean_abs_inv"), col(grouped[name], "pnl"),
                      label=name, alpha=0.7, color=color)
    ax[0].set_xlabel("mean |inventory|")
    ax[0].set_ylabel("PnL (ticks)")
    ax[0].set_title("Per-seed outcomes")
    ax[0].legend()

    x = np.arange(2)
    for j, (key, label, color) in enumerate((("spread_pnl", "spread capture", "tab:green"),
                                             ("inventory_pnl", "inventory PnL", "tab:red"))):
        stats = [mean_ci(col(grouped[n], key)) for n in names]
        ax[1].bar(x + (j - 0.5) * 0.35, [s[0] for s in stats], 0.35,
                  yerr=[s[1] for s in stats], label=label, color=color, capsize=3)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(names)
    ax[1].set_title("PnL decomposition (mean ± 95% CI)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig("docs/fair_comparison.png", dpi=120)
    print("\nsaved docs/fair_comparison.png")


if __name__ == "__main__":
    main()