import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.experiments import load_k, mean_ci, paired_ci, print_summary, run_many
from sim.flow import FlowParams
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread

TUNE_SEEDS = list(range(1, 21))
TEST_SEEDS = list(range(101, 131))


def col(rs, key):
    return np.array([r[key] for r in rs])


def main(n_events: int = 50_000) -> None:
    k = load_k()
    base = FlowParams()

    # ---- Stage 1: tune on seeds 1-20, no informed flow ----
    gammas = [0.02, 0.03, 0.05, 0.1, 0.2]
    halves = [0.5, 1.0, 1.5, 2.0, 3.0]
    configs = {f"AS_g{g}": (AvellanedaStoikov(gamma=g, sigma=base.sigma, k=k, horizon=10.0), base)
               for g in gammas}
    configs.update({f"fixed_{h}": (FixedSpread(half_spread=h), base) for h in halves})
    tune = run_many(configs, TUNE_SEEDS, n_events)
    print(f"k = {k:.3f}\n\nStage 1: tuning on seeds 1-20 (no informed flow)")
    print_summary(tune)

    best_as = max((n for n in tune if n.startswith("AS_")),
                  key=lambda n: col(tune[n], "sharpe").mean())
    target = col(tune[best_as], "avg_spread").mean()
    best_fx = min((n for n in tune if n.startswith("fixed_")),
                  key=lambda n: abs(col(tune[n], "avg_spread").mean() - target))
    gamma_star = float(best_as.split("g")[1])
    half_star = float(best_fx.split("_")[1])
    print(f"\nChosen on tuning seeds: gamma = {gamma_star} (best Sharpe), "
          f"baseline half-spread = {half_star} (closest quoted spread to A-S)")

    # ---- Stage 2: frozen choices on held-out seeds 101-130 ----
    levels = [0.0, 0.1, 0.25]
    out = {}
    for frac in levels:
        p = FlowParams(informed_frac=frac)
        cfg = {"A-S": (AvellanedaStoikov(gamma=gamma_star, sigma=p.sigma, k=k, horizon=10.0), p),
               "fixed": (FixedSpread(half_spread=half_star), p)}
        out[frac] = run_many(cfg, TEST_SEEDS, n_events)
        print(f"\n=== Held-out seeds 101-130 | informed share of market orders = {frac:.0%} ===")
        print_summary(out[frac])
        print("Paired difference, A-S minus fixed (mean ± 95% CI):")
        for key, label in [("pnl", "PnL"), ("spread_pnl", "spread PnL"),
                           ("inventory_pnl", "inventory+adv.sel. PnL"),
                           ("mean_abs_inv", "mean |inventory|"),
                           ("pnl_std", "PnL volatility"), ("sharpe", "block Sharpe")]:
            m, ci = paired_ci(col(out[frac]["A-S"], key), col(out[frac]["fixed"], key))
            print(f"  {label:<24}{m:>10.2f} ± {ci:.2f}")

    x = np.arange(len(levels))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for panel, key, title in ((ax[0], "pnl", "PnL"),
                              (ax[1], "inventory_pnl", "inventory + adverse-selection PnL"),
                              (ax[2], "sharpe", "block Sharpe")):
        for j, (name, color) in enumerate((("A-S", "tab:orange"), ("fixed", "tab:blue"))):
            stats = [mean_ci(col(out[f][name], key)) for f in levels]
            panel.bar(x + (j - 0.5) * 0.35, [m for m, _ in stats], 0.35,
                      yerr=[h for _, h in stats], label=name, color=color, capsize=3)
        panel.set_xticks(x)
        panel.set_xticklabels([f"{f:.0%}" for f in levels])
        panel.set_xlabel("informed share of market orders")
        panel.set_title(title)
    ax[0].legend()
    fig.suptitle(f"Held-out seeds 101-130 | A-S gamma = {gamma_star} vs fixed half-spread = {half_star}")
    fig.tight_layout()
    fig.savefig("docs/final_comparison.png", dpi=120)
    print("\nsaved docs/final_comparison.png")


if __name__ == "__main__":
    main()
    