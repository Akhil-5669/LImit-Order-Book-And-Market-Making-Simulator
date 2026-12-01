import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lob import Side
from sim.engine import simulate
from sim.flow import FlowParams


def main(n_events: int = 100_000, seed: int = 42) -> None:
    t0 = time.perf_counter()
    book, flow, res = simulate(n_events, FlowParams(offset_mean=8.0), seed)
    elapsed = time.perf_counter() - t0

    two_sided = ~np.isnan(res.best_bid) & ~np.isnan(res.best_ask)
    crossed = np.sum(res.best_bid[two_sided] >= res.best_ask[two_sided])
    spread = res.spread[two_sided]

    print(f"events              : {n_events:,} in {elapsed:.1f}s ({n_events/elapsed:,.0f} ev/s)")
    print(f"trades / volume     : {res.n_trades.sum():,} / {res.traded_qty.sum():,}")
    print(f"mean spread (ticks) : {spread.mean():.2f}")
    print(f"spread == 1 tick    : {np.mean(spread == 1):.1%}")
    print(f"one-sided book      : {1 - two_sided.mean():.2%} of events")
    print(f"crossed book events : {crossed}  (must be 0)")
    print(f"mean resting orders : {res.n_orders.mean():.1f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    s = slice(-5000, None)
    ax[0].plot(res.true_price[s], label="true price", lw=0.8)
    ax[0].plot(res.mid[s], label="mid", lw=0.8)
    ax[0].set_title("Mid-price tracks the latent price")
    ax[0].legend()

    ax[1].hist(spread, bins=range(1, int(spread.max()) + 2), edgecolor="k")
    ax[1].set_title("Spread distribution (ticks)")

    bids, asks = book.depth(Side.BUY, 10), book.depth(Side.SELL, 10)
    ax[2].bar([p for p, _ in bids], [q for _, q in bids], label="bids")
    ax[2].bar([p for p, _ in asks], [q for _, q in asks], label="asks")
    ax[2].set_title("Final book depth")
    ax[2].legend()

    fig.tight_layout()
    fig.savefig("docs/flow_check.png", dpi=120)
    print("saved docs/flow_check.png")


if __name__ == "__main__":
    main()