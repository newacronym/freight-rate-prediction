"""The model settings that were chosen by hand.

freight/robustness.py changes them one at a time and shows how little the results move.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # A rate more than this many times above or below its expected value is treated as corrupted.
    # Nothing in the data is close to the line: other rates stay within 1.10x, corrupted ones
    # start at 2.2x.
    corrupted_ratio: float = 1.5
    # Rates climb into every quarter end. Overlapping ramps of these lengths, in days, let the
    # climb accelerate.
    quarter_end_ramps: tuple[int, ...] = (45, 30, 15)
    # How flexible the smooth curves are.
    distance_knots: int = 12
    weight_knots: int = 10
    location_knots: int = 5
    # A city moves the rate by the same amount as a pickup and as a delivery.
    shared_location_curve: bool = True
    # The penalty only settles the overlap between blocks; with ~47k rows it shrinks nothing.
    ridge_penalty: float = 1e-3
    # Rounds of alternating between the shared effects and the lane effects.
    backfitting_rounds: int = 5


SUBMITTED = Settings()
