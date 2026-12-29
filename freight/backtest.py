"""Validation: how the models were compared and how accurate the chosen one was.

    python -m freight.backtest

The real task is to price November and December from January-October, so each forward window
trains on everything up to a cut-off and is scored on the following two months. A random
5-fold split is run only to show how misleading it would have been.

Writes the result tables to reports/tables/. The robustness checks are in
freight/robustness.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from freight.baselines import BoostedTrees, MedianRatePerMile, RateModelPlusTrees
from freight.data import ROOT, TRAIN_FILE, load_loads
from freight.features import ALL_BLOCKS, EQUIPMENT
from freight.market import MarketCalendar
from freight.model import RateModel
from freight.settings import SUBMITTED

REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"

# (last training day, last scored day)
FORWARD_WINDOWS = {
    "May-Jun": ("2025-04-30", "2025-06-30"),
    "Jul-Aug": ("2025-06-30", "2025-08-31"),
    "Sep-Oct": ("2025-08-31", "2025-10-31"),
}
DISTANCE_BANDS = {
    "under 250 miles": (0, 250),
    "250 to 1,000 miles": (250, 1000),
    "1,000 to 2,000 miles": (1000, 2000),
    "over 2,000 miles": (2000, np.inf),
}

ModelFactory = Callable[[MarketCalendar], object]

CANDIDATES: dict[str, ModelFactory] = {
    "Median rate per mile lookup": lambda market: MedianRatePerMile(),
    "Boosted trees with quote_signal": lambda market: BoostedTrees(market, use_quote_signal=True),
    "Boosted trees": lambda market: BoostedTrees(market, use_quote_signal=False),
    "Rate model": RateModel,
    "Rate model + trees on residuals": RateModelPlusTrees,
}


ALL_ROWS = slice(None)


@dataclass(frozen=True)
class Split:
    """One test: what a model may learn from and what it is scored on.

    The market calendar covers the training loads and the loads to price, and nothing later.
    That is what is known when the real predictions are made.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    market: MarketCalendar
    genuine: np.ndarray  # False for test rates that look corrupted

    @classmethod
    def between(cls, train: pd.DataFrame, test: pd.DataFrame) -> Split:
        market = MarketCalendar.from_loads(train, test)
        return cls(train, test, market, genuine=~looks_corrupted(train, test))

    def predict(self, make: ModelFactory) -> np.ndarray:
        return make(self.market).fit(self.train).predict(self.test)

    def score(self, predicted: np.ndarray, rows: np.ndarray | slice) -> dict[str, float]:
        return score(self.test["posted_rate"].to_numpy()[rows], predicted[rows])


def main() -> None:
    labeled = load_loads(TRAIN_FILE)
    windows = forward_splits(labeled)

    save("corrupted_filter", corrupted_filter(windows))
    save("model_comparison", compare_models(labeled, windows))
    save("ablation", ablation(windows))
    save("forward_metrics", forward_metrics(windows))
    save("error_distribution", error_distribution(windows))
    save("error_breakdown", error_breakdown(windows, pd.read_csv(TRAIN_FILE)))


def forward_splits(labeled: pd.DataFrame, windows=FORWARD_WINDOWS) -> dict[str, Split]:
    splits = {}
    for name, (train_end, test_end) in windows.items():
        train = labeled[labeled["date"] <= train_end]
        test = labeled[(labeled["date"] > train_end) & (labeled["date"] <= test_end)]
        splits[name] = Split.between(train, test)
    return splits


def random_splits(labeled: pd.DataFrame) -> list[Split]:
    folds = KFold(5, shuffle=True, random_state=0).split(labeled)
    return [Split.between(labeled.iloc[train], labeled.iloc[test]) for train, test in folds]


def looks_corrupted(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Test rates more than 1.5x away from a plain lookup table built on the training loads.

    The lookup is used, not the rate model, so that the model being judged has no say in which
    loads count. The flags only affect scoring: each model screens its own training rows.
    """
    expected = MedianRatePerMile().fit(train).predict(test)
    return implausible(test["posted_rate"].to_numpy(), expected)


def implausible(actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
    return np.abs(np.log(actual / expected)) > np.log(SUBMITTED.corrupted_ratio)


def score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {
        "loads": len(actual),
        "mape_%": 100 * np.mean(np.abs(error) / actual),
        "mae_$": np.mean(np.abs(error)),
        "rmse_$": np.sqrt(np.mean(error**2)),
        "r2": 1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2),
        "bias_%": 100 * np.mean(error / actual),
    }


def corrupted_filter(windows: dict[str, Split]) -> pd.DataFrame:
    """Would the rate model have picked different loads to leave out of the scoring?"""
    rows = {}
    for window, split in windows.items():
        by_lookup = ~split.genuine
        by_rate_model = implausible(split.test["posted_rate"].to_numpy(), split.predict(RateModel))
        rows[window] = {
            "loads": len(split.test),
            "flagged by the lookup": by_lookup.sum(),
            "flagged by the rate model": by_rate_model.sum(),
            "flagged by only one": (by_lookup != by_rate_model).sum(),
        }
    return pd.DataFrame(rows).T.rename_axis("window")


def compare_models(labeled: pd.DataFrame, windows: dict[str, Split]) -> pd.DataFrame:
    """Every candidate under the random split and in each forward window."""
    folds = random_splits(labeled)
    rows = {name: mape_row(make, folds, windows) for name, make in CANDIDATES.items()}
    return pd.DataFrame(rows).T.rename_axis("MAPE %")


def mape_row(make: ModelFactory, folds: list[Split], windows: dict[str, Split]):
    """One model's row. The last column also counts the test rates that look corrupted."""
    fold_scores = [fold.score(fold.predict(make), fold.genuine) for fold in folds]
    predicted = {window: split.predict(make) for window, split in windows.items()}
    clean = {w: s.score(predicted[w], s.genuine)["mape_%"] for w, s in windows.items()}
    everything = [s.score(predicted[w], ALL_ROWS)["mape_%"] for w, s in windows.items()]
    return {
        "Random 5-fold": np.average(
            [s["mape_%"] for s in fold_scores], weights=[s["loads"] for s in fold_scores]
        ),
        **clean,
        "Forward mean": np.mean(list(clean.values())),
        "Forward mean, all rates": np.mean(everything),
    }


def ablation(windows: dict[str, Split]) -> pd.DataFrame:
    """What each part of the rate model is worth in the forward windows."""

    def without(block: str) -> ModelFactory:
        blocks = tuple(b for b in ALL_BLOCKS if b != block)
        return lambda market: RateModel(market, blocks=blocks)

    variants: dict[str, ModelFactory] = {
        "Full rate model": RateModel,
        "without lane effects": lambda market: RateModel(market, lane_effects=False),
        "without screening corrupted rates": lambda market: RateModel(
            market, settings=replace(SUBMITTED, corrupted_ratio=np.inf)
        ),
    }
    # Location is tested in robustness.py: on known lanes the lane effects stand in for it.
    for block in ("quarter_end", "trend", "regime", "market_index", "weight"):
        variants[f"without {block}"] = without(block)

    rows = {}
    for name, make in variants.items():
        predicted = [split.predict(make) for split in windows.values()]
        clean = [s.score(p, s.genuine) for s, p in zip(windows.values(), predicted)]
        everything = [s.score(p, ALL_ROWS) for s, p in zip(windows.values(), predicted)]
        rows[name] = {
            "mape_%": np.mean([s["mape_%"] for s in clean]),
            "worst_window_bias_%": max((s["bias_%"] for s in clean), key=abs),
            "all rates, mape_%": np.mean([s["mape_%"] for s in everything]),
        }
    return pd.DataFrame(rows).T.rename_axis("variant")


def forward_metrics(windows: dict[str, Split]) -> pd.DataFrame:
    """All metrics for the rate model, with and without the corrupted rates in the test rows."""
    predicted = {window: split.predict(RateModel) for window, split in windows.items()}
    clean = {("clean rates", w): s.score(predicted[w], s.genuine) for w, s in windows.items()}
    everything = {("all rates", w): s.score(predicted[w], ALL_ROWS) for w, s in windows.items()}
    return pd.DataFrame(clean | everything).T.rename_axis(["scored on", "window"])


def forward_errors(windows: dict[str, Split]) -> pd.DataFrame:
    """The rate model's error on every test load, pooled over the windows."""
    parts = []
    for window, split in windows.items():
        predicted = split.predict(RateModel)
        actual = split.test["posted_rate"]
        parts.append(
            split.test.assign(
                window=window,
                genuine=split.genuine,
                error_pct=100 * (predicted / actual - 1),
                error_dollars=predicted - actual,
            )
        )
    return pd.concat(parts)


def error_distribution(windows: dict[str, Split]) -> pd.DataFrame:
    """How large the misses are, in percent and in dollars."""
    errors = forward_errors(windows)
    rows = {}
    for label, group in {"clean rates": errors[errors["genuine"]], "all rates": errors}.items():
        for unit, column in {"%": "error_pct", "$": "error_dollars"}.items():
            size = group[column].abs()
            rows[label, unit] = {
                "loads": len(size),
                "mean": size.mean(),
                "median": size.median(),
                "90th percentile": size.quantile(0.90),
                "95th percentile": size.quantile(0.95),
            }
    return pd.DataFrame(rows).T.rename_axis(["scored on", "absolute error in"])


def error_breakdown(windows: dict[str, Split], raw_labeled: pd.DataFrame) -> pd.DataFrame:
    """Does the model do worse on some kinds of load? Pooled over the windows, clean rates."""
    errors = forward_errors(windows).query("genuine")
    raw = raw_labeled.loc[errors.index]
    distance = errors["distance"]
    groups = {
        "all": errors["genuine"],
        **{name: errors["equipment"].eq(name) for name in EQUIPMENT},
        **{name: (distance > lo) & (distance <= hi) for name, (lo, hi) in DISTANCE_BANDS.items()},
        "weight given": raw["weight"].notna(),
        "weight missing": raw["weight"].isna(),
        "weight negative": raw["weight"] < 0,
        "market_index missing": raw["market_index"].isna(),
    }
    rows = {}
    for name, mask in groups.items():
        group = errors[mask]
        rows[name] = {
            "loads": len(group),
            "mape_%": group["error_pct"].abs().mean(),
            "bias_%": group["error_pct"].mean(),
            "mae_$": group["error_dollars"].abs().mean(),
        }
    return pd.DataFrame(rows).T.rename_axis("group")


def save(name: str, table: pd.DataFrame) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES / f"{name}.csv")
    print(f"\n{name}\n{table.round(3).to_string()}", flush=True)


if __name__ == "__main__":
    main()
