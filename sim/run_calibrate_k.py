import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analytics.experiments import CALIBRATION_FILE, run_many
from sim.flow import FlowParams
from strategies.baseline import FixedSpread


def main(n_events: int = 50_000, n_seeds: int = 8) -> None:
    params = FlowParams()
    nominal = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    configs = {f"d{d}": (FixedSpread(half_spread=d), params) for d in nominal}
    grouped = run_many(configs, list(range(1, n_seeds + 1)), n_events, max_inventory=10**6)

    dist, rate = [], []
    print(f"{'nominal':>8}{'posted half-spread':>20}{'fills/side/time':>17}")
    for d in nominal:
        rs = grouped[f"d{d}"]
        x = float(np.mean([r["avg_spread"] for r in rs])) / 2
        y = float(np.mean([r["fill_rate"] for r in rs])) / 2
        print(f"{d:>8}{x:>20.2f}{y:>17.4f}")
        if y > 0:
            dist.append(x)
            rate.append(y)

    log_rate = np.log(rate)
    slope, intercept = np.polyfit(dist, log_rate, 1)
    k, amp = -float(slope), float(np.exp(intercept))
    resid = log_rate - (intercept + slope * np.array(dist))
    tot = np.sum((log_rate - log_rate.mean()) ** 2)
    r2 = 1 - float(np.sum(resid ** 2) / tot) if tot > 0 else float("nan")
    print(f"\nFit: rate(d) = A * exp(-k * d)   A = {amp:.3f}   k = {k:.3f}   R^2 = {r2:.3f}")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.semilogy(dist, rate, "o", label="measured")
    grid = np.linspace(min(dist), max(dist), 50)
    ax.semilogy(grid, amp * np.exp(-k * grid), label=f"fit, k = {k:.2f}")
    ax.set_xlabel("quote distance from mid (ticks)")
    ax.set_ylabel("fills per side per unit time")
    ax.set_title("Fill intensity vs quote distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig("docs/k_calibration.png", dpi=120)

    if k <= 0:
        print("Warning: fitted k <= 0, so fills do not fall with distance. Not saved.")
        return
    CALIBRATION_FILE.write_text(json.dumps({"k": k, "A": amp, "r2": r2, "n_events": n_events}))
    print(f"saved {CALIBRATION_FILE} and docs/k_calibration.png")


if __name__ == "__main__":
    main()