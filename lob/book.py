from __future__ import annotations
import heapq
from collections import deque
from typing import Optional

from .order import Order, Side, Trade


class OrderBook:
    """
    Price-time priority limit order book. Prices are integer ticks.

    Per side:
      _levels[side][price] -> deque of resting orders (FIFO = time priority)
      _qty[side][price]    -> live quantity at that level
      _heaps[side]         -> lazy heap of prices (BUY stores -price)
    Cancels are lazy: the order is zeroed and skipped when the matcher meets it.
    """

    def __init__(self) -> None:
        self._levels = {Side.BUY: {}, Side.SELL: {}}
        self._qty = {Side.BUY: {}, Side.SELL: {}}
        self._heaps = {Side.BUY: [], Side.SELL: []}
        self._orders: dict[int, Order] = {}
        self._clock = 0

    # ---------- internals ----------
    @staticmethod
    def _key(side: Side, price: int) -> int:
        return -price if side is Side.BUY else price

    def _best(self, side: Side) -> Optional[int]:
        heap = self._heaps[side]
        while heap:
            price = -heap[0] if side is Side.BUY else heap[0]
            if self._qty[side].get(price, 0) > 0:
                return price
            heapq.heappop(heap)          # stale entry
        return None

    def _rest(self, order: Order) -> None:
        side, price = order.side, order.price
        if price not in self._levels[side]:
            self._levels[side][price] = deque()
            self._qty[side][price] = 0
            heapq.heappush(self._heaps[side], self._key(side, price))
        self._levels[side][price].append(order)
        self._qty[side][price] += order.qty
        self._orders[order.id] = order

    def _match(self, taker: Order, limit: Optional[int]) -> list[Trade]:
        opp = Side.SELL if taker.side is Side.BUY else Side.BUY
        trades: list[Trade] = []
        while taker.qty > 0:
            best = self._best(opp)
            if best is None:
                break
            if limit is not None:
                if taker.side is Side.BUY and best > limit:
                    break
                if taker.side is Side.SELL and best < limit:
                    break
            queue = self._levels[opp][best]
            while taker.qty > 0 and queue:
                maker = queue[0]
                if maker.qty == 0:       # cancelled ghost
                    queue.popleft()
                    continue
                fill = min(taker.qty, maker.qty)
                maker.qty -= fill
                taker.qty -= fill
                self._qty[opp][best] -= fill
                trades.append(Trade(best, fill, maker.id, taker.id,
                                    taker.side, self._clock))
                if maker.qty == 0:
                    queue.popleft()
                    del self._orders[maker.id]
            if self._qty[opp][best] == 0:
                del self._levels[opp][best]
                del self._qty[opp][best]
        return trades

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    # ---------- public API ----------
    def submit_limit(self, order: Order) -> list[Trade]:
        if order.id in self._orders:
            raise ValueError(f"duplicate order id {order.id}")
        if order.price is None or order.qty <= 0:
            raise ValueError("limit order needs a price and positive qty")
        order.ts = self._tick()
        trades = self._match(order, order.price)
        if order.qty > 0:
            self._rest(order)
        return trades

    def submit_market(self, order: Order) -> list[Trade]:
        if order.qty <= 0:
            raise ValueError("qty must be positive")
        order.ts = self._tick()
        return self._match(order, None)   # any unfilled remainder is dropped

    def cancel(self, order_id: int) -> bool:
        order = self._orders.pop(order_id, None)
        if order is None:
            return False
        side, price = order.side, order.price
        self._qty[side][price] -= order.qty
        order.qty = 0                       # lazy removal from the deque
        if self._qty[side][price] == 0:
            del self._levels[side][price]
            del self._qty[side][price]
        return True

    def modify(self, order_id: int, new_qty: int | None = None,
               new_price: int | None = None) -> list[Trade] | None:
        """Reducing qty at the same price keeps priority. Anything else is
        cancel + resubmit and loses priority (standard exchange behaviour)."""
        order = self._orders.get(order_id)
        if order is None:
            return None
        if new_qty == 0:
            self.cancel(order_id)
            return []
        same_price = new_price is None or new_price == order.price
        if same_price and new_qty is not None and new_qty <= order.qty:
            self._qty[order.side][order.price] -= order.qty - new_qty
            order.qty = new_qty
            return []
        side, owner = order.side, order.owner
        price = order.price if new_price is None else new_price
        qty = order.qty if new_qty is None else new_qty
        self.cancel(order_id)
        return self.submit_limit(Order(order_id, side, price, qty, owner=owner))
     
    def has_order(self, order_id: int) -> bool:
        return order_id in self._orders

    @property
    def n_orders(self) -> int:
        return len(self._orders)   

    # ---------- market data ----------
    def best_bid(self) -> Optional[int]:
        return self._best(Side.BUY)

    def best_ask(self) -> Optional[int]:
        return self._best(Side.SELL)

    def spread(self) -> Optional[int]:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b

    def mid(self) -> Optional[float]:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (a + b) / 2

    def depth(self, side: Side, n: int = 5) -> list[tuple[int, int]]:
        prices = sorted(self._qty[side], reverse=(side is Side.BUY))[:n]
        return [(p, self._qty[side][p]) for p in prices]