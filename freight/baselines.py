"""Models the rate model was compared against. None of them is used for the submission."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from freight.features import EQUIPMENT, TREND_ORIGIN, days_to_quarter_end
from freight.market import MarketCalendar
from freight.model import RateModel


class MedianRatePerMile:
    """Lookup table: median rate per mile for each equipment type and distance band.

    backtest.py also uses it to decide which test rates look corrupted. Medians are not moved by
    the corrupted rates in the training loads.
    """

    BANDS = [0, 100, 200, 300, 400, 500, 750, 1000, 1500, 2000, 2500, np.inf]

    def fit(self, loads: pd.DataFrame) -> MedianRatePerMile:
        rate_per_mile = loads["posted_rate"] / loads["distance"]
        self.table_ = rate_per_mile.groupby(self._keys(loads), observed=True).median()
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays(self._keys(loads))
        return loads["distance"].to_numpy() * self.table_.reindex(keys).to_numpy()

    def _keys(self, loads: pd.DataFrame) -> list[pd.Series]:
        return [loads["equipment"], pd.cut(loads["distance"], self.BANDS, labels=False)]


class BoostedTrees:
    """Gradient boosting on log(rate per mile).

    It gets every advantage the rate model has: the same target, the same corrupted rates
    removed, coordinates, market_index and days to quarter end.
    """

    def __init__(self, market: MarketCalendar, use_quote_signal: bool):
        self.market = market
        self.use_quote_signal = use_quote_signal

    def fit(self, loads: pd.DataFrame) -> BoostedTrees:
        loads = loads.drop(index=RateModel(self.market).fit(loads).corrupted_)
        self.trees_ = boosting().fit(
            tree_features(loads, self.use_quote_signal),
            np.log(loads["posted_rate"] / loads["distance"]),
        )
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        features = tree_features(loads, self.use_quote_signal)
        return loads["distance"].to_numpy() * np.exp(self.trees_.predict(features))


class RateModelPlusTrees:
    """The rate model with gradient boosting on its residuals, to test for missed structure."""

    def __init__(self, market: MarketCalendar):
        self.market = market

    def fit(self, loads: pd.DataFrame) -> RateModelPlusTrees:
        self.rate_model_ = RateModel(self.market).fit(loads)
        loads = loads.drop(index=self.rate_model_.corrupted_)
        residual = np.log(loads["posted_rate"] / self.rate_model_.predict(loads))
        self.trees_ = boosting(max_iter=150).fit(tree_features(loads, False), residual)
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        correction = self.trees_.predict(tree_features(loads, False))
        return self.rate_model_.predict(loads) * np.exp(correction)


def tree_features(loads: pd.DataFrame, use_quote_signal: bool) -> pd.DataFrame:
    columns = ["distance", "weight", "market_index"]
    columns += [f"{end}_{axis}" for end in ("pickup", "delivery") for axis in ("lat", "lon")]
    if use_quote_signal:
        columns.append("quote_signal")
    return loads[columns].assign(
        equipment=loads["equipment"].map({name: i for i, name in enumerate(EQUIPMENT)}),
        day=(loads["date"] - TREND_ORIGIN).dt.days,
        weekday=loads["date"].dt.dayofweek,
        days_to_quarter_end=days_to_quarter_end(loads["date"]),
    )


def boosting(max_iter: int = 600) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        random_state=0,
    )
