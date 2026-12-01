from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from lob import OrderBook, Side
from .flow import FlowParams, OrderFlow
from .market_maker import MarketMaker


@dataclass
class Recording:
    t: np.ndarray
    mid: np.ndarray
    true_price: np.ndarray
    quote_bid: np.ndarray          # NaN until the first quote
    quote_ask: np.ndarray
    inventory: np.ndarray
    equity: np.ndarray
    fill_idx: np.ndarray           # event index of each market-maker fill
    fill_price: np.ndarray
    fill_dir: np.ndarray           # +1 market maker bought, -1 sold
    fill_qty: np.ndarray
    snap_idx: np.ndarray           # event indices of book snapshots
    snaps: list                    # per snapshot: (bids, asks), each a list of (price, qty)


def simulate_recorded(strategy, n_events: int, params: FlowParams = FlowParams(),
                      seed: int = 0, warmup: int = 5000, quote_qty: int = 5,
                      max_inventory: int = 50, requote_dt: float = 1.0,
                      snap_every: int = 20, snap_until: int = 8000,
                      snap_levels: int = 60) -> Recording:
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
    qb = np.empty(n_events)
    qa = np.empty(n_events)
    inv = np.empty(n_events)
    equity = np.empty(n_events)
    fills: list[tuple] = []
    snap_idx: list[int] = []
    snaps: list = []

    for i in range(n_events):
        ev = flow.step()
        for tr in ev.trades:
            if tr.maker_id >= mm.id_base:      # market maker was resting
                fills.append((i, tr.price, -1 if tr.taker_side is Side.BUY else 1, tr.qty))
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
        qb[i] = np.nan if mm.last_bid is None else mm.last_bid
        qa[i] = np.nan if mm.last_ask is None else mm.last_ask
        inv[i] = mm.inventory
        equity[i] = mm.cash + mm.inventory * last_mid

        if i < snap_until and i % snap_every == 0:
            snap_idx.append(i)
            snaps.append((book.depth(Side.BUY, snap_levels), book.depth(Side.SELL, snap_levels)))

    f = np.array(fills, dtype=float).reshape(-1, 4)
    return Recording(
        t, mid, tp, qb, qa, inv, equity,
        f[:, 0].astype(int), f[:, 1], f[:, 2].astype(int), f[:, 3].astype(int),
        np.array(snap_idx), snaps,
    )