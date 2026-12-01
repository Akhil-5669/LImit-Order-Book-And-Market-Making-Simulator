from analytics.pnl import decompose
from sim.mm_engine import simulate_with_mm
from strategies.avellaneda_stoikov import AvellanedaStoikov
from strategies.baseline import FixedSpread


def test_decomposition_adds_up_exactly():
    res = simulate_with_mm(AvellanedaStoikov(), 20000, seed=2)
    d = decompose(res)
    assert abs(d["spread_pnl"] + d["inventory_pnl"] - d["total"]) < 1e-6


def test_quoted_spread_is_at_least_one_tick():
    res = simulate_with_mm(FixedSpread(half_spread=1.0), 10000, seed=3)
    assert res.avg_quoted_spread >= 1.0