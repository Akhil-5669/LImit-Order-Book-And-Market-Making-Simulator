import pytest
from lob import Order, OrderBook, Side

B, S = Side.BUY, Side.SELL


def limit(book, oid, side, price, qty):
    return book.submit_limit(Order(oid, side, price, qty))


def test_rest_without_cross():
    book = OrderBook()
    assert limit(book, 1, B, 99, 10) == []
    assert limit(book, 2, S, 101, 10) == []
    assert (book.best_bid(), book.best_ask(), book.spread(), book.mid()) == (99, 101, 2, 100.0)


def test_full_fill_trades_at_maker_price():
    book = OrderBook()
    limit(book, 1, S, 100, 10)
    trades = limit(book, 2, B, 105, 10)        # aggressive buy, price improvement
    assert len(trades) == 1 and trades[0].price == 100 and trades[0].qty == 10
    assert book.best_ask() is None and book.best_bid() is None


def test_partial_fill_rests_remainder():
    book = OrderBook()
    limit(book, 1, S, 100, 4)
    trades = limit(book, 2, B, 100, 10)
    assert sum(t.qty for t in trades) == 4
    assert book.depth(B) == [(100, 6)]


def test_multi_level_sweep():
    book = OrderBook()
    limit(book, 1, S, 100, 5)
    limit(book, 2, S, 101, 5)
    limit(book, 3, S, 102, 5)
    trades = limit(book, 4, B, 101, 20)
    assert [(t.price, t.qty) for t in trades] == [(100, 5), (101, 5)]
    assert book.best_ask() == 102 and book.best_bid() == 101


def test_time_priority_fifo():
    book = OrderBook()
    limit(book, 1, S, 100, 5)
    limit(book, 2, S, 100, 5)
    trades = limit(book, 3, B, 100, 5)
    assert trades[0].maker_id == 1


def test_cancel_removes_liquidity_and_skips_ghost():
    book = OrderBook()
    limit(book, 1, S, 100, 5)
    limit(book, 2, S, 100, 5)
    assert book.cancel(1) is True
    assert book.cancel(1) is False
    trades = limit(book, 3, B, 100, 5)
    assert trades[0].maker_id == 2


def test_market_order_on_empty_book():
    book = OrderBook()
    assert book.submit_market(Order(1, B, None, 10)) == []


def test_market_order_sweeps_and_drops_remainder():
    book = OrderBook()
    limit(book, 1, S, 100, 3)
    limit(book, 2, S, 101, 3)
    trades = book.submit_market(Order(3, B, None, 10))
    assert sum(t.qty for t in trades) == 6
    assert book.best_ask() is None and book.best_bid() is None


def test_modify_reduce_keeps_priority():
    book = OrderBook()
    limit(book, 1, S, 100, 10)
    limit(book, 2, S, 100, 10)
    book.modify(1, new_qty=5)
    trades = limit(book, 3, B, 100, 5)
    assert trades[0].maker_id == 1


def test_modify_increase_loses_priority():
    book = OrderBook()
    limit(book, 1, S, 100, 5)
    limit(book, 2, S, 100, 5)
    book.modify(1, new_qty=8)
    trades = limit(book, 3, B, 100, 5)
    assert trades[0].maker_id == 2


def test_duplicate_id_rejected():
    book = OrderBook()
    limit(book, 1, B, 99, 5)
    with pytest.raises(ValueError):
        limit(book, 1, B, 98, 5)