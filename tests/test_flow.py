from lob import OrderBook
from sim.flow import FlowParams, OrderFlow


def run(seed: int, n: int = 20000):
    book = OrderBook()
    flow = OrderFlow(book, FlowParams(), seed=seed)
    trades = 0
    for _ in range(n):
        ev = flow.step()
        trades += len(ev.trades)
        b, a = book.best_bid(), book.best_ask()
        if b is not None and a is not None:
            assert b < a, "book is crossed"
    return trades, book.n_orders


def test_book_never_crossed():
    run(1)


def test_same_seed_is_reproducible():
    assert run(7) == run(7)


def test_different_seeds_differ():
    assert run(1) != run(2)


def test_book_stays_populated():
    _, n_orders = run(3)
    assert n_orders > 10