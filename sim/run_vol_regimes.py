import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.calibration import fit_k
from analytics.experiments import load_k, mean_ci, print_summary, run_many
from sim.flow import FlowParams
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def col(rs, key):
    return np.array([r[key] for r in rs])


def main(n_events: int = 50_000, n_seeds: int = 20) -> None:
    k_global = load_k()
    seeds = list(range(101, 101 + n_seeds))
    sigmas = [0.25, 0.5, 1.0, 2.0]

    print(f"global k = {k_global:.3f}\nPer-regime calibration of k")
    ks = {}
    for s in sigmas:
        fit = fit_k(FlowParams(sigma=s))
        ks[s] = fit["k"] if fit["k"] > 0 else k_global
        print(f"  sigma = {s:<5} k = {fit['k']:.3f}   R^2 = {fit['r2']:.3f}")

    results = {}
    for s in sigmas:
        p = FlowParams(sigma=s)
        configs = {
            "AS_global_k": (AvellanedaStoikov(gamma=0.1, sigma=s, k=k_global, horizon=10.0), p),
            "AS_local_k": (AvellanedaStoikov(gamma=0.1, sigma=s, k=ks[s], horizon=10.0), p),
            "fixed_1.0": (FixedSpread(half_spread=1.0), p),
        }
        results[s] = run_many(configs, seeds, n_events)
        print(f"\n=== sigma = {s} (k_local = {ks[s]:.3f}) ===")
        print_summary(results[s])

    names = ["AS_global_k", "AS_local_k", "fixed_1.0"]
    colors = ["tab:orange", "tab:red", "tab:blue"]
    x = np.arange(len(sigmas))
    width = 0.27
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for panel, key, title in ((ax[0], "pnl", "PnL"),
                              (ax[1], "inventory_pnl", "inventory + adverse-selection PnL")):
        for j, (name, color) in enumerate(zip(names, colors)):
            stats = [mean_ci(col(results[s][name], key)) for s in sigmas]
            panel.bar(x + (j - 1) * width, [m for m, _ in stats], width,
                      yerr=[h for _, h in stats], label=name, color=color, capsize=3)
        panel.set_xticks(x)
        panel.set_xticklabels([str(s) for s in sigmas])
        panel.set_xlabel("latent price volatility sigma")
        panel.set_title(title)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig("docs/vol_regimes_recalibrated.png", dpi=120)
    print("\nsaved docs/vol_regimes_recalibrated.png")


if __name__ == "__main__":
    main()
