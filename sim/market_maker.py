from __future__ import annotations
import math

from lob import Order, OrderBook, Side, Trade


class MarketMaker:
    """
    Posts one bid and one ask into the real book and refreshes them on demand.
    Fills happen only when background flow trades against the quotes, and the
    quotes queue behind existing orders, so queue position is modelled for free.
    """

    def __init__(self, book: OrderBook, strategy, quote_qty: int = 5,
                 max_inventory: int = 50, id_base: int = 10**9) -> None:
        self.book = book
        self.strategy = strategy
        self.quote_qty = quote_qty
        self.max_inventory = max_inventory
        self.id_base = id_base
        self.inventory = 0
        self.cash = 0.0            # in tick-units
        self.n_fills = 0
        self.filled_qty = 0
        self._next_id = id_base
        self._live: list[int] = []
        self._spread_sum = 0.0
        self._n_quotes = 0
        self.last_bid: int | None = None
        self.last_ask: int | None = None
        

    @property
    def avg_quoted_spread(self) -> float:
        return self._spread_sum / self._n_quotes if self._n_quotes else float("nan")

    def on_trades(self, trades: list[Trade]) -> None:
        for tr in trades:
            if tr.maker_id >= self.id_base:        # we were resting
                direction = -1 if tr.taker_side is Side.BUY else 1
            elif tr.taker_id >= self.id_base:      # we were aggressing
                direction = 1 if tr.taker_side is Side.BUY else -1
            else:
                continue
            self.inventory += direction * tr.qty
            self.cash -= direction * tr.price * tr.qty
            self.n_fills += 1
            self.filled_qty += tr.qty

    def _post(self, side: Side, price: int, qty: int) -> None:
        if qty <= 0:
            return
        oid = self._next_id
        self._next_id += 1
        trades = self.book.submit_limit(Order(oid, side, price, qty, owner="mm"))
        self.on_trades(trades)                     # empty by construction (passive quotes)
        if self.book.has_order(oid):
            self._live.append(oid)

    def requote(self, t: float, fallback_mid: float | None) -> None:
        for oid in self._live:                     # cancel old quotes first, so the
            self.book.cancel(oid)                  # reference mid excludes our own orders
        self._live.clear()

        mid = self.book.mid()
        if mid is None:
            mid = fallback_mid
        if mid is None:
            return

        bid_px, ask_px = self.strategy.quote(mid, self.inventory, t)
        bid, ask = math.floor(bid_px), math.ceil(ask_px)

        best_bid, best_ask = self.book.best_bid(), self.book.best_ask()
        if best_ask is not None:
            bid = min(bid, best_ask - 1)           # stay passive: never cross the book
        if best_bid is not None:
            ask = max(ask, best_bid + 1)
        bid = max(bid, 1)
        if ask <= bid:
            ask = bid + 1

        self._spread_sum += ask - bid
        self._n_quotes += 1
        self.last_bid, self.last_ask = bid, ask

        buy_room = self.max_inventory - self.inventory
        sell_room = self.inventory + self.max_inventory
        self._post(Side.BUY, bid, min(self.quote_qty, buy_room))
        self._post(Side.SELL, ask, min(self.quote_qty, sell_room))