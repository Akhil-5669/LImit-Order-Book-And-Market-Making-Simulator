from dataclasses import dataclass


@dataclass
class FixedSpread:
    """Quote symmetrically around the mid, ignoring inventory."""
    half_spread: float = 2.0
    name: str = "fixed_spread"

    def quote(self, mid: float, inventory: int, t: float) -> tuple[float, float]:
        return mid - self.half_spread, mid + self.half_spread