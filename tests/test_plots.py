import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.plots import (fill_masks, markout_curve, plot_heatmap, plot_markout,
                             plot_strategy_compare)
from sim.flow import FlowParams
from sim.record import simulate_recorded
from strategies.avellaneda_stoikov import AvellanedaStoikov


def _rec():
    return simulate_recorded(AvellanedaStoikov(), 6000, FlowParams(), seed=11, snap_until=1000)


def test_fill_masks_are_consistent():
    rec = _rec()
    masks = fill_masks(rec)
    n = len(rec.fill_idx)
    assert n > 0
    assert all(len(m) == n for m in masks.values())
    assert not np.any(masks["reducing"] & masks["adding"])
    a, _ = markout_curve(rec)
    b, _ = markout_curve(rec, mask=masks["all"])
    assert np.allclose(a, b, equal_nan=True)


def test_plot_functions_return_figures_when_no_path_given():
    rec = _rec()
    for fig in (plot_heatmap(rec), plot_strategy_compare({"A-S": rec}), plot_markout({"A-S": rec})):
        assert hasattr(fig, "savefig")
        plt.close(fig)