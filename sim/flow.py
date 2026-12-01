from __future__ import annotations
import math
from dataclasses import dataclass, field

import numpy as np

from lob import Order, OrderBook, Side, Trade


@dataclass(frozen=True)
class FlowParams:
    limit_rate: float = 10.0       # limit orders per unit time (both sides combined)
    market_rate: float = 2.0       # market orders per unit time
    cancel_rate: float = 0.1       # per resting order, per unit time
    sigma: float = 0.5             # latent price volatility, ticks per sqrt(time)
    start_price: float = 1000.0    # ticks
    offset_mean: float = 8.0       # mean distance (ticks) behind the touch
    limit_qty_max: int = 10
    market_qty_max: int = 5
    owner: str = "noise"
    informed_frac: float = 0.0       # share of market orders placed by informed traders
    informed_threshold: float = 0.5  # min |latent price - mid| (ticks) to act on


@dataclass(slots=True)
class Event:
    t: float
    kind: str                      # "limit" | "market" | "cancel"
    trades: list[Trade] = field(default_factory=list)


class OrderFlow:
    """
    Background flow around a latent random-walk price.

    Time model: competing exponential clocks. The next event arrives after
    Exp(total_rate), and its type is drawn in proportion to each clock's rate.
    The cancel clock scales with the number of resting orders.

    Informed market orders trade in the direction of (latent price - book mid)
    whenever that gap is at least informed_threshold; otherwise they are random.
    """

    def __init__(self, book: OrderBook, params: FlowParams = FlowParams(),
                 seed: int = 0) -> None:
        self.book = book
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.true_price = params.start_price
        self._next_id = 1          # market-maker orders use a separate id range
        self._live: list[int] = []  # ids that may still be resting (lazily cleaned)

    # ---------- helpers ----------
    def _new_id(self) -> int:
        oid = self._next_id
        self._next_id += 1
        return oid

    def _random_side(self) -> Side:
        return Side.BUY if self.rng.random() < 0.5 else Side.SELL

    # ---------- event generators ----------
    def _limit(self) -> list[Trade]:
        side = self._random_side()
        k = int(self.rng.geometric(1.0 / (1.0 + self.p.offset_mean))) - 1   # k >= 0
        base = math.floor(self.true_price)
        price = base - k if side is Side.BUY else base + 1 + k
        price = max(1, price)
        qty = int(self.rng.integers(1, self.p.limit_qty_max + 1))
        oid = self._new_id()
        trades = self.book.submit_limit(Order(oid, side, price, qty, owner=self.p.owner))
        if self.book.has_order(oid):
            self._live.append(oid)
        return trades

    def _market(self) -> list[Trade]:
        p = self.p
        side = self._random_side()
        if p.informed_frac > 0 and self.rng.random() < p.informed_frac:
            mid = self.book.mid()
            if mid is not None:
                gap = self.true_price - mid
                if abs(gap) >= p.informed_threshold:
                    side = Side.BUY if gap > 0 else Side.SELL
        qty = int(self.rng.integers(1, p.market_qty_max + 1))
        return self.book.submit_market(Order(self._new_id(), side, None, qty,
                                             owner=p.owner))

    def _cancel(self) -> None:
        # uniform pick among live orders; stale ids (already filled) are discarded
        while self._live:
            i = int(self.rng.integers(len(self._live)))
            oid = self._live[i]
            self._live[i] = self._live[-1]
            self._live.pop()
            if self.book.cancel(oid):
                return

    # ---------- main step ----------
    def step(self) -> Event:
        p = self.p
        r_limit = p.limit_rate
        r_market = p.market_rate
        r_cancel = p.cancel_rate * self.book.n_orders
        total = r_limit + r_market + r_cancel

        dt = float(self.rng.exponential(1.0 / total))
        self.t += dt
        self.true_price += p.sigma * math.sqrt(dt) * float(self.rng.standard_normal())

        u = self.rng.random() * total
        if u < r_limit:
            return Event(self.t, "limit", self._limit())
        if u < r_limit + r_market:
            return Event(self.t, "market", self._market())
        self._cancel()
        return Event(self.t, "cancel")