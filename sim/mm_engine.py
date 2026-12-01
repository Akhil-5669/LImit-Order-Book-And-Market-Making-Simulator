from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from lob import OrderBook
from .flow import FlowParams, OrderFlow
from .market_maker import MarketMaker


@dataclass
class MMResult:
    t: np.ndarray
    mid: np.ndarray
    true_price: np.ndarray
    inventory: np.ndarray
    cash: np.ndarray
    equity: np.ndarray         # cash + inventory marked at the book mid
    n_fills: int
    filled_qty: int
    avg_quoted_spread: float


def simulate_with_mm(strategy, n_events: int, params: FlowParams = FlowParams(),
                     seed: int = 0, warmup: int = 5000, quote_qty: int = 5,
                     max_inventory: int = 50, requote_dt: float = 1.0) -> MMResult:
    book = OrderBook()
    flow = OrderFlow(book, params, seed)
    for _ in range(warmup):
        flow.step()

    mm = MarketMaker(book, strategy, quote_qty, max_inventory)
    m0 = book.mid()
    last_mid = m0 if m0 is not None else params.start_price
    next_requote = flow.t

    t = np.empty(n_events)
    mid = np.empty(n_events)
    tp = np.empty(n_events)
    inv = np.empty(n_events)
    cash = np.empty(n_events)
    equity = np.empty(n_events)

    for i in range(n_events):
        ev = flow.step()
        mm.on_trades(ev.trades)
        if ev.t >= next_requote:
            mm.requote(ev.t, last_mid)
            next_requote = ev.t + requote_dt
        m = book.mid()
        if m is not None:
            last_mid = m
        t[i] = ev.t
        mid[i] = last_mid
        tp[i] = flow.true_price
        inv[i] = mm.inventory
        cash[i] = mm.cash
        equity[i] = mm.cash + mm.inventory * last_mid

    return MMResult(t, mid, tp, inv, cash, equity, mm.n_fills, mm.filled_qty,
                    mm.avg_quoted_spread)