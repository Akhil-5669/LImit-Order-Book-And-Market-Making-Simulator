import numpy as np

from sim.flow import FlowParams
from sim.mm_engine import simulate_with_mm
from sim.record import simulate_recorded
from strategies.avellaneda_stoikov import AvellanedaStoikov


def test_recording_matches_engine():
    s = AvellanedaStoikov()
    rec = simulate_recorded(s, 6000, FlowParams(), seed=3, snap_until=1000)
    res = simulate_with_mm(s, 6000, FlowParams(), seed=3)
    assert np.allclose(rec.equity, res.equity)


def test_inventory_equals_signed_fills():
    rec = simulate_recorded(AvellanedaStoikov(), 6000, FlowParams(), seed=4, snap_until=1000)
    assert rec.inventory[-1] == int(np.sum(rec.fill_dir * rec.fill_qty))


def test_snapshots_are_recorded_and_not_crossed():
    rec = simulate_recorded(AvellanedaStoikov(), 3000, FlowParams(), seed=5,
                            snap_every=20, snap_until=1000)
    assert len(rec.snaps) == 50
    for bids, asks in rec.snaps:
        assert bids and asks
        assert max(p for p, _ in bids) < min(p for p, _ in asks)