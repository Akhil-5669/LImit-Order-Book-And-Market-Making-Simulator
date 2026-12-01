import math
from dataclasses import dataclass


@dataclass
class AvellanedaStoikov:
    """
    Avellaneda-Stoikov quotes (stationary form: fixed effective horizon).

      reservation price  r = mid - q * gamma * sigma^2 * tau
      total spread       d = gamma * sigma^2 * tau + (2/gamma) * ln(1 + gamma/k)
      bid = r - d/2,  ask = r + d/2

    gamma: risk aversion        sigma: price vol (ticks per sqrt(time))
    k:     order-arrival decay (how fast fill probability falls with quote distance)
    tau:   effective holding horizon in simulation time units
    """
    gamma: float = 0.1
    sigma: float = 0.5
    k: float = 1.5
    horizon: float = 10.0
    name: str = "avellaneda_stoikov"

    def quote(self, mid: float, inventory: int, t: float) -> tuple[float, float]:
        risk = self.gamma * self.sigma ** 2 * self.horizon
        reservation = mid - inventory * risk
        spread = risk + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.k)
        return reservation - spread / 2, reservation + spread / 2