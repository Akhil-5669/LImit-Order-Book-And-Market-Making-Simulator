from __future__ import annotations
import numpy as np


def decompose(res) -> dict:
    """
    equity change per event = spread edge + inventory mark-to-market, exactly:
      spread edge   = d(cash) + d(inventory) * mid_now
      inventory PnL = inventory_before * d(mid)
    """
    edge = np.diff(res.cash) + np.diff(res.inventory) * res.mid[1:]
    inv_pnl = res.inventory[:-1] * np.diff(res.mid)
    return {
        "spread_pnl": float(edge.sum()),
        "inventory_pnl": float(inv_pnl.sum()),
        "total": float(res.equity[-1] - res.equity[0]),
    }


def block_stats(equity: np.ndarray, block: int = 500) -> tuple[float, float]:
    """Std of PnL increments per block, and a Sharpe-like ratio (mean / std)."""
    inc = np.diff(equity[::block])
    if len(inc) < 2:
        return float("nan"), float("nan")
    sd = float(inc.std(ddof=1))
    return sd, (float(inc.mean()) / sd if sd > 0 else float("nan"))