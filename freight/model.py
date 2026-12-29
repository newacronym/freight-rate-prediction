"""The rate model: a log-additive regression plus a shrunken effect for each lane."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from freight.features import ALL_BLOCKS, DesignMatrix
from freight.market import MarketCalendar
from freight.settings import SUBMITTED, Settings

# Screening settles in two rounds on this data. The limit only guards against an endless loop.
MAX_SCREENING_ROUNDS = 20


class RateModel:
    """Predicts posted_rate as distance x exp(additive effects + lane effect).

    Working on log(rate per mile) turns the multiplicative pricing structure into a sum. Its
    linear trend carries on past the last training day, where a regression tree would predict a
    constant.
    """

    def __init__(
        self,
        market: MarketCalendar,
        blocks: tuple[str, ...] = ALL_BLOCKS,
        lane_effects: bool = True,
        settings: Settings = SUBMITTED,
    ):
        self.market = market
        self.blocks = blocks
        self.lane_effects = lane_effects
        self.settings = settings

    def fit(self, loads: pd.DataFrame) -> RateModel:
        self.design_ = DesignMatrix(self.market, self.blocks, self.settings).fit(loads)
        X = self.design_.transform(loads)
        y = np.log(loads["posted_rate"] / loads["distance"]).to_numpy()
        lanes = _lanes(loads)

        keep = self._screen_corrupted_rates(X, y)
        self.corrupted_ = loads.index[~keep]
        X, y, lanes = X[keep], y[keep], lanes[keep]

        # Backfitting: alternate between the shared effects and the lane effects.
        self.lane_effect_ = pd.Series(dtype=float)
        for _ in range(self.settings.backfitting_rounds if self.lane_effects else 1):
            self.regression_ = self._regression().fit(X, y - self._lane_term(lanes))
            residual = pd.Series(y - self.regression_.predict(X), index=lanes.index)
            if self.lane_effects:
                self.lane_effect_ = shrunken_means(residual, lanes)
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        log_rate_per_mile = self.regression_.predict(self.design_.transform(loads))
        log_rate_per_mile = log_rate_per_mile + self._lane_term(_lanes(loads))
        return loads["distance"].to_numpy() * np.exp(log_rate_per_mile)

    def coefficients(self, block: str) -> np.ndarray:
        """The fitted coefficients of one feature block, in log units."""
        start = 0
        for name, size in self.design_.block_sizes_.items():
            if name == block:
                return self.regression_.coef_[start : start + size]
            start += size
        raise KeyError(block)

    def _screen_corrupted_rates(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Refit without rates that are implausible for their own load until none are left."""
        keep = np.ones(len(y), dtype=bool)
        for _ in range(MAX_SCREENING_ROUNDS):
            residual = y - self._regression().fit(X[keep], y[keep]).predict(X)
            plausible = np.abs(residual) < np.log(self.settings.corrupted_ratio)
            if np.array_equal(plausible, keep):
                return keep
            keep = plausible
        raise RuntimeError(f"Screening did not settle in {MAX_SCREENING_ROUNDS} rounds")

    def _regression(self) -> Ridge:
        return Ridge(alpha=self.settings.ridge_penalty)

    def _lane_term(self, lanes: pd.Series) -> np.ndarray:
        """The lane's own effect, or zero for a lane that was never seen."""
        return lanes.map(self.lane_effect_).fillna(0.0).to_numpy(dtype=float)


def shrunken_means(residual: pd.Series, lanes: pd.Series) -> pd.Series:
    """Average residual per lane, pulled towards zero when the lane has few loads.

    The amount of shrinkage is estimated from the data (empirical Bayes): it is the ratio of
    load-to-load noise to genuine variation between lanes.
    """
    stats = residual.groupby(lanes).agg(["mean", "var", "size"])
    repeated = stats[stats["size"] > 1]
    noise = np.average(repeated["var"], weights=repeated["size"] - 1)
    between = max(repeated["mean"].var() - (noise / repeated["size"]).mean(), 1e-12)
    return stats["mean"] * stats["size"] / (stats["size"] + noise / between)


def _lanes(loads: pd.DataFrame) -> pd.Series:
    return loads["pickup"] + " > " + loads["delivery"]
