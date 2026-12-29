"""Columns of the log-rate regression, built as named blocks so each can be switched off.

quote_signal is deliberately absent. See the README and freight/explore.py: it tracks the
rate per mile almost perfectly in nine training months, but with a sign that flips from month
to month. In August, and in the period being predicted, no link to anything else was found.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from freight.market import MarketCalendar
from freight.settings import SUBMITTED, Settings

EQUIPMENT = ("Dry Van", "Reefer", "Flatbed")
TREND_ORIGIN = pd.Timestamp("2025-01-01")

ALL_BLOCKS = (
    "equipment",
    "distance",
    "weight",
    "location",
    "market_index",
    "trend",
    "regime",
    "quarter_end",
)


def days_to_quarter_end(dates: pd.Series) -> pd.Series:
    """0 on the last day of a quarter, 1 the day before, and so on."""
    return (dates + pd.offsets.QuarterEnd(0) - dates).dt.days


class DesignMatrix:
    """Maps cleaned loads to regression columns. Anything learned comes from fit() only."""

    def __init__(
        self,
        market: MarketCalendar,
        blocks: tuple[str, ...] = ALL_BLOCKS,
        settings: Settings = SUBMITTED,
    ):
        self.market = market
        self.blocks = blocks
        self.settings = settings

    def fit(self, loads: pd.DataFrame) -> DesignMatrix:
        knots = self.settings
        self.median_weight_ = loads["weight"].median()
        self.distance_spline_ = _spline(knots.distance_knots, "quantile").fit(
            _column(np.log(loads["distance"]))
        )
        self.weight_spline_ = _spline(knots.weight_knots, "quantile").fit(
            _column(self._weight_filled(loads))
        )
        # Pickup and delivery share one curve, so both ends are pooled to place the knots.
        self.location_splines_ = {
            axis: _spline(knots.location_knots, "uniform").fit(
                np.vstack([_column(loads[f"pickup_{axis}"]), _column(loads[f"delivery_{axis}"])])
            )
            for axis in ("lat", "lon")
        }
        self.known_regimes_ = np.sort(self._regime(loads).unique())
        self.block_sizes_ = {
            block: self._columns(block, loads.head(1)).shape[1] for block in self.blocks
        }
        return self

    def transform(self, loads: pd.DataFrame) -> np.ndarray:
        return np.hstack([self._columns(block, loads) for block in self.blocks])

    def _columns(self, block: str, loads: pd.DataFrame) -> np.ndarray:
        return getattr(self, f"_{block}_block")(loads)

    # --- what the load is -----------------------------------------------------------

    def _equipment_block(self, loads: pd.DataFrame) -> np.ndarray:
        unknown = set(loads["equipment"]) - set(EQUIPMENT)
        if unknown:
            raise ValueError(f"Unknown equipment types: {sorted(unknown)}")
        return np.column_stack([loads["equipment"].eq(name) for name in EQUIPMENT]).astype(float)

    def _distance_block(self, loads: pd.DataFrame) -> np.ndarray:
        return self.distance_spline_.transform(_column(np.log(loads["distance"])))

    def _weight_block(self, loads: pd.DataFrame) -> np.ndarray:
        curve = self.weight_spline_.transform(_column(self._weight_filled(loads)))
        return np.hstack([curve, _column(loads["weight"].isna())])

    def _weight_filled(self, loads: pd.DataFrame) -> pd.Series:
        return loads["weight"].fillna(self.median_weight_)

    # --- where it goes --------------------------------------------------------------

    def _location_block(self, loads: pd.DataFrame) -> np.ndarray:
        """A smooth function of coordinates, summed over both ends of the trip.

        Using coordinates and not city names is what lets the model price cities that never
        appear in training.
        """
        pickup, delivery = (
            np.hstack(
                [
                    spline.transform(_column(loads[f"{end}_{axis}"]))
                    for axis, spline in self.location_splines_.items()
                ]
            )
            for end in ("pickup", "delivery")
        )
        if self.settings.shared_location_curve:
            return pickup + delivery
        return np.hstack([pickup, delivery])

    # --- when it moves --------------------------------------------------------------

    def _market_index_block(self, loads: pd.DataFrame) -> np.ndarray:
        return _column(loads["market_index"])

    def _trend_block(self, loads: pd.DataFrame) -> np.ndarray:
        return _column((loads["date"] - TREND_ORIGIN).dt.days / 365.0)

    def _regime_block(self, loads: pd.DataFrame) -> np.ndarray:
        """One level per market regime. A regime never seen in training keeps the last level."""
        regime = self._regime(loads).clip(upper=self.known_regimes_[-1])
        return np.column_stack([regime.eq(r) for r in self.known_regimes_]).astype(float)

    def _regime(self, loads: pd.DataFrame) -> pd.Series:
        regime = loads["date"].map(self.market.regime)
        if regime.isna().any():
            raise ValueError("Some load dates are missing from the market calendar")
        return regime.astype(int)

    def _quarter_end_block(self, loads: pd.DataFrame) -> np.ndarray:
        """Ramps into quarter end, one set per equipment type because the size differs."""
        days_left = days_to_quarter_end(loads["date"]).to_numpy()
        lengths = self.settings.quarter_end_ramps
        ramps = np.column_stack([np.clip(1 - days_left / n, 0, None) for n in lengths])
        equipment = self._equipment_block(loads)
        return np.hstack([ramps * equipment[:, [i]] for i in range(len(EQUIPMENT))])


def _spline(n_knots: int, knots: str) -> SplineTransformer:
    # Linear extrapolation: Laredo lies south of every training city.
    return SplineTransformer(
        n_knots=n_knots, degree=3, knots=knots, extrapolation="linear", include_bias=False
    )


def _column(values) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(-1, 1)
