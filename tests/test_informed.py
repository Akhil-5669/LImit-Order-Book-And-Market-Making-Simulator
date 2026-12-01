from lob import Order, OrderBook, Side
from sim.flow import FlowParams, OrderFlow
from sim.mm_engine import simulate_with_mm
from strategies.baseline import FixedSpread


def _flow_with_book(true_price: float, seed: int) -> OrderFlow:
    book = OrderBook()
    book.submit_limit(Order(10**6 + 1, Side.BUY, 99, 100))
    book.submit_limit(Order(10**6 + 2, Side.SELL, 101, 100))
    flow = OrderFlow(book, FlowParams(informed_frac=1.0), seed=seed)
    flow.true_price = true_price
    return flow


def test_informed_buys_when_latent_price_is_above_mid():
    for seed in range(20):
        trades = _flow_with_book(103.0, seed)._market()
        assert trades and all(t.taker_side is Side.BUY for t in trades)


def test_informed_sells_when_latent_price_is_below_mid():
    for seed in range(20):
        trades = _flow_with_book(97.0, seed)._market()
        assert trades and all(t.taker_side is Side.SELL for t in trades)


def test_book_never_crossed_with_informed_flow():
    book = OrderBook()
    flow = OrderFlow(book, FlowParams(informed_frac=0.5), seed=9)
    for _ in range(10000):
        flow.step()
        b, a = book.best_bid(), book.best_ask()
        if b is not None and a is not None:
            assert b < a


def test_zero_informed_share_is_deterministic():
    a = simulate_with_mm(FixedSpread(), 5000, FlowParams(), seed=5)
    b = simulate_with_mm(FixedSpread(), 5000, FlowParams(informed_frac=0.0), seed=5)
    assert a.equity[-1] == b.equity[-1]