import numpy as np

from analytics.experiments import load_k
from analytics.plots import HORIZONS, markout_curve, plot_heatmap, plot_markout, plot_strategy_compare
from sim.flow import FlowParams
from sim.record import simulate_recorded
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def main(n_events: int = 50_000, seed: int = 7) -> None:
    params = FlowParams()
    k = load_k()
    strategies = {
        "A-S": AvellanedaStoikov(gamma=0.05, sigma=params.sigma, k=k, horizon=10.0),
        "fixed": FixedSpread(half_spread=1.0),
    }
    recs = {name: simulate_recorded(s, n_events, params, seed) for name, s in strategies.items()}

    plot_heatmap(recs["A-S"], "docs/viz_book_heatmap.png",
                 f"Order book liquidity, first 8,000 events (A-S market maker, seed {seed})")
    plot_strategy_compare(recs, "docs/viz_strategy_compare.png")
    plot_markout(recs, "docs/viz_markout.png")

    print(f"k = {k:.3f} | seed {seed} | {n_events:,} events")
    for name, r in recs.items():
        m, _ = markout_curve(r)
        print(f"\n{name}: {len(r.fill_idx)} fills, final inventory {r.inventory[-1]:.0f}, "
              f"final PnL {r.equity[-1] - r.equity[0]:.0f}")
        print("  markout (ticks/share): " + "  ".join(f"h{h}:{v:.2f}" for h, v in zip(HORIZONS, m)))
    print("\nsaved docs/viz_book_heatmap.png, docs/viz_strategy_compare.png, docs/viz_markout.png")


if __name__ == "__main__":
    main()