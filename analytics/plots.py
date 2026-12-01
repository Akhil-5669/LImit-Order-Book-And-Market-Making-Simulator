from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HORIZONS = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]
COLORS = ("tab:orange", "tab:blue", "tab:green")


def _finish(fig, path):
    """Save and close when a path is given; otherwise hand the figure back."""
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return None
    return fig


def plot_heatmap(rec, path=None, title: str = ""):
    """Liquidity heatmap: asks red (+), bids blue (-), pale gap = the spread."""
    n_win = int(rec.snap_idx[-1]) + 1
    prices = [p for bids, asks in rec.snaps for p, _ in bids + asks]
    pmin, pmax = min(prices), max(prices)
    grid = np.zeros((pmax - pmin + 1, len(rec.snaps)))
    for j, (bids, asks) in enumerate(rec.snaps):
        for p, q in bids:
            grid[p - pmin, j] = -q
        for p, q in asks:
            grid[p - pmin, j] = q
    nz = np.abs(grid[grid != 0])
    vmax = float(np.percentile(nz, 98)) if nz.size else 1.0

    fig, ax = plt.subplots(figsize=(13, 6))
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="coolwarm",
                   vmin=-vmax, vmax=vmax, interpolation="nearest",
                   extent=[rec.snap_idx[0], rec.snap_idx[-1], pmin - 0.5, pmax + 0.5])
    x = np.arange(n_win)
    ax.plot(x, rec.mid[:n_win], color="black", lw=0.9, label="book mid")
    ax.plot(x, rec.true_price[:n_win], color="magenta", lw=0.9, ls="--", label="latent price")
    inside = rec.fill_idx < n_win
    buys, sells = inside & (rec.fill_dir > 0), inside & (rec.fill_dir < 0)
    ax.scatter(rec.fill_idx[buys], rec.fill_price[buys], marker="^", s=38, c="lime",
               edgecolors="black", linewidths=0.6, label="MM bought", zorder=5)
    ax.scatter(rec.fill_idx[sells], rec.fill_price[sells], marker="v", s=38, c="gold",
               edgecolors="black", linewidths=0.6, label="MM sold", zorder=5)
    lo, hi = rec.mid[:n_win].min(), rec.mid[:n_win].max()
    ax.set_ylim(lo - 10, hi + 10)
    ax.set_xlabel("event index")
    ax.set_ylabel("price (ticks)")
    ax.set_title(title or "Limit order book liquidity")
    ax.legend(loc="upper left", ncol=4)
    fig.colorbar(im, ax=ax, label="resting quantity (bids negative, asks positive)")
    return _finish(fig, path)


def plot_strategy_compare(recs: dict, path=None, window: int = 20_000):
    names = list(recs)
    first = recs[names[0]]
    w = min(window, len(first.mid))
    x = np.arange(w)
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    ax[0].plot(x, first.mid[:w], color="black", lw=0.8, label="book mid")
    ax[0].plot(x, first.true_price[:w], color="magenta", lw=0.8, ls="--", label="latent price")
    ax[0].fill_between(x, first.quote_bid[:w], first.quote_ask[:w], step="post",
                       alpha=0.35, color="tab:orange", label=f"{names[0]} quote band")
    ax[0].set_title(f"Price path and {names[0]} quotes")
    ax[0].set_ylabel("price (ticks)")
    ax[0].legend(loc="upper left", ncol=3)

    for name, color in zip(names, COLORS):
        r = recs[name]
        ax[1].plot(x, r.inventory[:w], color=color, lw=0.8, label=name)
        ax[2].plot(x, r.equity[:w] - r.equity[0], color=color, lw=0.9, label=name)
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].set_title("Inventory")
    ax[2].set_title("Cumulative PnL (cash + inventory at mid)")
    ax[2].set_xlabel("event index")
    ax[1].legend(loc="upper left")
    return _finish(fig, path)


def fill_masks(rec) -> dict:
    """Classify each market-maker fill by what it did to the position.
    'reducing' = moved inventory toward zero, 'adding' = moved it away.
    Fills made from a flat position are in neither group."""
    inv_before = np.concatenate(([0.0], rec.inventory[:-1]))[rec.fill_idx]
    signed = rec.fill_dir * inv_before
    return {"all": np.ones(len(signed), dtype=bool),
            "reducing": signed < 0,
            "adding": signed > 0}


def markout_curve(rec, horizons=HORIZONS, mask=None):
    """Quantity-weighted mean of dir * (mid[fill + h] - fill price), ticks per share."""
    n = len(rec.mid)
    sel = np.ones(len(rec.fill_idx), dtype=bool) if mask is None else mask
    means, ses = [], []
    for h in horizons:
        ok = sel & (rec.fill_idx + h < n)
        if not ok.any():
            means.append(np.nan)
            ses.append(np.nan)
            continue
        idx = rec.fill_idx[ok]
        pnl = rec.fill_dir[ok] * (rec.mid[idx + h] - rec.fill_price[ok])
        w = rec.fill_qty[ok].astype(float)
        m = float(np.sum(w * pnl) / np.sum(w))
        means.append(m)
        ses.append(float(np.sqrt(np.sum((w * (pnl - m)) ** 2)) / np.sum(w)))
    return np.array(means), np.array(ses)


def plot_markout(recs: dict, path=None, horizons=HORIZONS):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    pos = np.arange(len(horizons))
    for name, color in zip(recs, COLORS):
        m, se = markout_curve(recs[name], horizons)
        ax.errorbar(pos, m, yerr=1.96 * se, marker="o", capsize=3, color=color, label=name)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(h) for h in horizons])
    ax.set_xlabel("events after the fill")
    ax.set_ylabel("average PnL per share vs mid (ticks)")
    ax.set_title("Markout: what the price does after the market maker is filled")
    ax.legend()
    return _finish(fig, path)