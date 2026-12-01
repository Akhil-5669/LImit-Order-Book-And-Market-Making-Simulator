import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.experiments import load_k, mean_ci, run_many
from sim.flow import FlowParams
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def col(rs, key):
    return np.array([r[key] for r in rs])


def gamma_sweep(n_events: int, seeds: list[int], k: float) -> None:
    params = FlowParams()
    gammas = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    configs = {f"g{g}": (AvellanedaStoikov(gamma=g, sigma=params.sigma, k=k, horizon=10.0), params)
               for g in gammas}
    grouped = run_many(configs, seeds, n_events)

    print("\nRisk-aversion sweep (mean over seeds)")
    print(f"{'gamma':>7}{'PnL':>10}{'mean|inv|':>11}{'PnL vol':>9}{'quoted sprd':>13}{'fills':>8}")
    rows = []
    for g in gammas:
        rs = grouped[f"g{g}"]
        row = [g] + [float(col(rs, key).mean())
                     for key in ("pnl", "mean_abs_inv", "pnl_std", "avg_spread", "fills")]
        rows.append(row)
        print(f"{row[0]:>7}{row[1]:>10.1f}{row[2]:>11.2f}{row[3]:>9.1f}{row[4]:>13.2f}{row[5]:>8.0f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for row in rows:
        ax[0].scatter(row[3], row[1])
        ax[0].annotate(f"g={row[0]}", (row[3], row[1]))
        ax[1].scatter(row[2], row[1])
        ax[1].annotate(f"g={row[0]}", (row[2], row[1]))
    ax[0].set_xlabel("PnL volatility (per 500-event block)")
    ax[0].set_ylabel("PnL (ticks)")
    ax[0].set_title("Risk-return frontier")
    ax[1].set_xlabel("mean |inventory|")
    ax[1].set_ylabel("PnL (ticks)")
    ax[1].set_title("PnL vs inventory held")
    fig.tight_layout()
    fig.savefig("docs/gamma_sweep.png", dpi=120)


def vol_sweep(n_events: int, seeds: list[int], k: float, fixed_half: float = 1.0) -> None:
    sigmas = [0.25, 0.5, 1.0, 2.0]
    configs = {}
    for s in sigmas:
        p = FlowParams(sigma=s)
        configs[f"AS_s{s}"] = (AvellanedaStoikov(gamma=0.1, sigma=s, k=k, horizon=10.0), p)
        configs[f"FX_s{s}"] = (FixedSpread(half_spread=fixed_half), p)
    grouped = run_many(configs, seeds, n_events)

    print(f"\nVolatility regimes (fixed half-spread = {fixed_half}; NOT spread-matched)")
    print(f"{'sigma':>6}{'strategy':>6}{'PnL':>10}{'mean|inv|':>11}{'PnL vol':>9}{'quoted sprd':>13}")
    for s in sigmas:
        for tag in ("AS", "FX"):
            rs = grouped[f"{tag}_s{s}"]
            print(f"{s:>6}{tag:>6}{col(rs, 'pnl').mean():>10.1f}{col(rs, 'mean_abs_inv').mean():>11.2f}"
                  f"{col(rs, 'pnl_std').mean():>9.1f}{col(rs, 'avg_spread').mean():>13.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(sigmas))
    for panel, (key, title) in zip(ax, (("pnl", "PnL"), ("mean_abs_inv", "mean |inventory|"),
                                        ("avg_spread", "quoted spread (ticks)"))):
        for j, (tag, label, color) in enumerate((("AS", "A-S", "tab:orange"),
                                                 ("FX", "fixed", "tab:blue"))):
            stats = [mean_ci(col(grouped[f"{tag}_s{s}"], key)) for s in sigmas]
            panel.bar(x + (j - 0.5) * 0.35, [m for m, _ in stats], 0.35,
                      yerr=[c for _, c in stats], label=label, color=color, capsize=3)
        panel.set_xticks(x)
        panel.set_xticklabels([str(s) for s in sigmas])
        panel.set_xlabel("latent price volatility sigma")
        panel.set_title(title)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig("docs/vol_regimes.png", dpi=120)


def main(n_events: int = 50_000, n_seeds: int = 20) -> None:
    k = load_k()
    seeds = list(range(1, n_seeds + 1))
    print(f"k = {k:.3f} | {n_seeds} seeds x {n_events:,} events per config")
    gamma_sweep(n_events, seeds, k)
    vol_sweep(n_events, seeds, k)
    print("\nsaved docs/gamma_sweep.png and docs/vol_regimes.png")


if __name__ == "__main__":
    main()