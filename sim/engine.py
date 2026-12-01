from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from lob import OrderBook
from .flow import FlowParams, OrderFlow

KIND_CODE = {"limit": 0, "market": 1, "cancel": 2}


@dataclass
class SimResult:
    t: np.ndarray
    kind: np.ndarray
    true_price: np.ndarray
    best_bid: np.ndarray       # NaN when that side is empty
    best_ask: np.ndarray
    n_trades: np.ndarray
    traded_qty: np.ndarray
    n_orders: np.ndarray

    @property
    def mid(self) -> np.ndarray:
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread(self) -> np.ndarray:
        return self.best_ask - self.best_bid


def simulate(n_events: int, params: FlowParams = FlowParams(), seed: int = 0,
             warmup: int = 5000) -> tuple[OrderBook, OrderFlow, SimResult]:
    book = OrderBook()
    flow = OrderFlow(book, params, seed)
    for _ in range(warmup):
        flow.step()

    t = np.empty(n_events)
    kind = np.empty(n_events, dtype=np.int8)
    tp = np.empty(n_events)
    bb = np.empty(n_events)
    ba = np.empty(n_events)
    nt = np.empty(n_events, dtype=np.int32)
    tq = np.empty(n_events, dtype=np.int32)
    no = np.empty(n_events, dtype=np.int32)

    for i in range(n_events):
        ev = flow.step()
        b, a = book.best_bid(), book.best_ask()
        t[i] = ev.t
        kind[i] = KIND_CODE[ev.kind]
        tp[i] = flow.true_price
        bb[i] = np.nan if b is None else b
        ba[i] = np.nan if a is None else a
        nt[i] = len(ev.trades)
        tq[i] = sum(tr.qty for tr in ev.trades)
        no[i] = book.n_orders

    return book, flow, SimResult(t, kind, tp, bb, ba, nt, tq, no)