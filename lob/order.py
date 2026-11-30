from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Side(Enum):
    BUY = 1
    SELL = -1


@dataclass(slots=True)
class Order:
    id: int
    side: Side
    price: Optional[int]   # integer ticks; None means market order
    qty: int               # remaining quantity (mutates as it fills)
    ts: int = 0            # assigned by the book on arrival
    owner: str = ""        # lets us tell market-maker orders from background flow


@dataclass(frozen=True, slots=True)
class Trade:
    price: int             # always the resting (maker) order's price
    qty: int
    maker_id: int
    taker_id: int
    taker_side: Side
    ts: int