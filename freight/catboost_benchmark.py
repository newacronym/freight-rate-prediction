"""Optional: CatBoost with cities and lanes as categories, scored like every other model.

    python -m pip install catboost
    python -m freight.catboost_benchmark

Kept apart from backtest.py so that nothing else in the project needs catboost. Takes about a
minute.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from freight.backtest import forward_splits, mape_row, random_splits, save
from freight.baselines import tree_features
from freight.data import TRAIN_FILE, load_loads
from freight.market import MarketCalendar
from freight.model import RateModel

CATEGORIES = ["pickup", "delivery", "lane"]


class CatBoost:
    """Same target, features and screening of corrupted rates as BoostedTrees, plus categories."""

    def __init__(self, market: MarketCalendar):
        self.market = market

    def fit(self, loads: pd.DataFrame) -> CatBoost:
        loads = loads.drop(index=RateModel(self.market).fit(loads).corrupted_)
        self.trees_ = CatBoostRegressor(
            iterations=1500,
            learning_rate=0.06,
            depth=6,
            cat_features=CATEGORIES,
            random_seed=0,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ).fit(self._features(loads), np.log(loads["posted_rate"] / loads["distance"]))
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        return loads["distance"].to_numpy() * np.exp(self.trees_.predict(self._features(loads)))

    def _features(self, loads: pd.DataFrame) -> pd.DataFrame:
        return tree_features(loads, use_quote_signal=False).assign(
            pickup=loads["pickup"],
            delivery=loads["delivery"],
            lane=loads["pickup"] + " > " + loads["delivery"],
        )


def main() -> None:
    labeled = load_loads(TRAIN_FILE)
    row = mape_row(CatBoost, random_splits(labeled), forward_splits(labeled))
    table = pd.DataFrame({"CatBoost with cities and lanes": row}).T
    save("catboost_benchmark", table.rename_axis("MAPE %"))


if __name__ == "__main__":
    main()
