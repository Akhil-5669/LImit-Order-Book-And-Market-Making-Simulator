import numpy as np

from lob import OrderBook, Side, Trade
from sim.flow import FlowParams, OrderFlow
from sim.market_maker import MarketMaker
from sim.mm_engine import simulate_with_mm
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def test_fixed_spread_is_symmetric():
    bid, ask = FixedSpread(half_spread=2.0).quote(100.0, 7, 0.0)
    assert (bid, ask) == (98.0, 102.0)


def test_as_skews_quotes_against_inventory():
    s = AvellanedaStoikov()
    b0, a0 = s.quote(100.0, 0, 0.0)
    b1, a1 = s.quote(100.0, 10, 0.0)
    assert abs((b0 + a0) / 2 - 100.0) < 1e-9     # flat inventory: centred on mid
    assert b1 < b0 and a1 < a0                   # long inventory: both quotes shift down


def test_fill_accounting():
    mm = MarketMaker(OrderBook(), FixedSpread())
    # a seller hit our resting bid: we bought 3 at 100
    mm.on_trades([Trade(100, 3, mm.id_base, 5, Side.SELL, 1)])
    assert (mm.inventory, mm.cash) == (3, -300.0)
    # a buyer lifted our resting ask: we sold 3 at 101
    mm.on_trades([Trade(101, 3, mm.id_base + 1, 6, Side.BUY, 2)])
    assert (mm.inventory, mm.cash) == (0, -300.0 + 303.0)


def test_inventory_limit_respected():
    res = simulate_with_mm(AvellanedaStoikov(), 20000, seed=1, max_inventory=20)
    assert np.all(np.abs(res.inventory) <= 20)


def test_book_never_crossed_with_mm():
    book = OrderBook()
    flow = OrderFlow(book, FlowParams(), seed=4)
    mm = MarketMaker(book, AvellanedaStoikov())
    next_requote = 0.0
    for _ in range(20000):
        ev = flow.step()
        mm.on_trades(ev.trades)
        if ev.t >= next_requote:
            mm.requote(ev.t, book.mid())
            next_requote = ev.t + 1.0
        b, a = book.best_bid(), book.best_ask()
        if b is not None and a is not None:
            assert b < a