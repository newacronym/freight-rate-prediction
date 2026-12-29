"""Robustness: what happens when the future differs from the past, or a setting is changed.

    python -m freight.robustness

Uses the same forward windows and the same scoring as freight/backtest.py. Writes the result
tables to reports/tables/.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

from freight.backtest import ModelFactory, Split, forward_splits, save
from freight.baselines import BoostedTrees
from freight.data import TRAIN_FILE, VALIDATION_FILE, city_coordinates, load_loads
from freight.features import ALL_BLOCKS, EQUIPMENT, days_to_quarter_end
from freight.market import MarketCalendar, detect_regimes, remove_weekly_cycle
from freight.model import RateModel
from freight.settings import SUBMITTED

# 8 of the 72 cities in the validation file are new, so the simulation hides 8 of the 64.
HIDDEN_CITIES = 8
HIDDEN_CITY_DRAWS = 5
# Laredo, one of the new cities, lies 2.9 degrees south of every training city. With the ten
# southernmost cities hidden, Tampa lies 3.0 degrees south of the ones that are left.
SOUTHERN_CITIES = 10

MONTHLY_WINDOWS = {
    f"trained to {pd.Timestamp(train_end):%d %b}": (train_end, test_end)
    for train_end, test_end in [
        ("2025-03-31", "2025-05-31"),
        ("2025-04-30", "2025-06-30"),
        ("2025-05-31", "2025-07-31"),
        ("2025-06-30", "2025-08-31"),
        ("2025-07-31", "2025-09-30"),
        ("2025-08-31", "2025-10-31"),
    ]
}

SETTING_CHANGES = {
    "corrupted_ratio": [1.3, 1.8, 2.0],
    "quarter_end_ramps": [(30, 15), (60, 30), (60, 40, 20), (30,), (45,), (60,)],
    "distance_knots": [6, 10, 16],
    "weight_knots": [6, 14],
    "location_knots": [4, 8],
    "shared_location_curve": [False],
    "ridge_penalty": [0.01, 0.1, 1.0],
    "backfitting_rounds": [1, 3, 10],
}


def main() -> None:
    labeled = load_loads(TRAIN_FILE)
    to_price = load_loads(VALIDATION_FILE)
    windows = forward_splits(labeled)

    save("regime_breaks", error_around_regime_breaks(windows))
    save("shift_adjustment", shift_adjustment(windows))
    save("unknown_market_index", unknown_market_index(windows))
    save("quarter_end", quarter_end_surge(windows))
    save("unseen_cities", unseen_cities(labeled, windows))
    save("southern_cities", southern_cities(labeled, windows))
    save("monthly_windows", monthly_windows(labeled))
    save("sensitivity", sensitivity(labeled, to_price, windows))
    save("break_threshold", break_threshold(labeled, to_price))
    save("forecast_stability", forecast_stability(labeled, to_price))


# --- when the market moves --------------------------------------------------------------


def after_unforeseen_break(split: Split) -> np.ndarray:
    """Marks test loads that move after a regime break the model had not seen in training."""
    last_known = split.train["date"].map(split.market.regime).max()
    return (split.test["date"].map(split.market.regime) > last_known).to_numpy()


def error_around_regime_breaks(windows: dict[str, Split]) -> pd.DataFrame:
    rows = {}
    for window, split in windows.items():
        predicted = split.predict(RateModel)
        after = after_unforeseen_break(split)
        for label, mask in {"known regime": ~after, "after a break": after}.items():
            if mask.any():
                rows[window, label] = split.score(predicted, mask & split.genuine)
    return pd.DataFrame(rows).T.rename_axis(["window", "period"])


def shift_adjustment(windows: dict[str, Split]) -> pd.DataFrame:
    """An idea that is not in the submitted model: learn from how far market_index jumped.

    After an unforeseen break the submitted model keeps the last rate level it knew. Here the
    level also moves by the size of the new jump, times the ratio between rate level and jump
    size at the breaks inside the training period. The jump is measured afresh for each day,
    only from the index up to that day, because later days would not be known in live use.
    """
    rows = {}
    for window, split in windows.items():
        model = RateModel(split.market).fit(split.train)
        predicted = model.predict(split.test)

        last_training_day = split.train["date"].max()
        seen = jump_sizes(split.market.up_to(last_training_day))
        level_changes = np.diff(model.coefficients("regime"))
        ratio = np.dot(seen, level_changes) / np.dot(seen, seen)

        moved = {}
        for day in split.test["date"].unique():
            jumps = jump_sizes(split.market.up_to(day))
            moved[day] = jumps[jumps.index > last_training_day].sum()
        adjusted = predicted * np.exp(ratio * split.test["date"].map(moved).to_numpy())
        rows[window] = {
            "breaks seen in training": len(seen),
            "ratio": ratio,
            "submitted, mape_%": split.score(predicted, split.genuine)["mape_%"],
            "adjusted, mape_%": split.score(adjusted, split.genuine)["mape_%"],
        }
    return with_mean(pd.DataFrame(rows).T, ["submitted, mape_%", "adjusted, mape_%"])


def jump_sizes(market: MarketCalendar, days: int = 14) -> pd.Series:
    """How far market_index moved at each break: up to two weeks after against two weeks before."""
    level = remove_weekly_cycle(market.daily_index)
    sizes = {}
    for day in market.regime_starts():
        before, after = level[level.index < day], level[level.index >= day]
        sizes[day] = after.iloc[:days].mean() - before.iloc[-days:].mean()
    return pd.Series(sizes, dtype=float)


def unknown_market_index(windows: dict[str, Split]) -> pd.DataFrame:
    """What if market_index were not known in advance?

    The provided files include it for every load to price. Here the test loads get a simple
    forecast instead: the weekday averages of the last four training weeks.
    """
    rows = {}
    for window, split in windows.items():
        model = RateModel(split.market).fit(split.train)
        recent = split.train.groupby("date")["market_index"].mean().iloc[-28:]
        by_weekday = recent.groupby(recent.index.dayofweek).mean()
        forecast = split.test.assign(
            market_index=split.test["date"].dt.dayofweek.map(by_weekday).to_numpy()
        )
        rows[window] = {
            "supplied, mape_%": split.score(model.predict(split.test), split.genuine)["mape_%"],
            "forecast, mape_%": split.score(model.predict(forecast), split.genuine)["mape_%"],
        }
    return with_mean(pd.DataFrame(rows).T)


def quarter_end_surge(windows: dict[str, Split]) -> pd.DataFrame:
    """Does the surge learned from past quarter ends fit the next one, as December needs?

    Scores the last ten days of June and of September, always predicted from earlier data.
    """
    no_surge = tuple(block for block in ALL_BLOCKS if block != "quarter_end")
    rows = {}
    for window, quarter_end in {"May-Jun": "June", "Sep-Oct": "September"}.items():
        split = windows[window]
        with_term = split.predict(RateModel)
        without_term = split.predict(lambda market: RateModel(market, blocks=no_surge))
        last_days = (days_to_quarter_end(split.test["date"]) < 10).to_numpy() & split.genuine
        for equipment in EQUIPMENT:
            mask = last_days & split.test["equipment"].eq(equipment).to_numpy()
            rows[quarter_end, equipment] = {
                "loads": mask.sum(),
                "bias_%": split.score(with_term, mask)["bias_%"],
                "bias_without_term_%": split.score(without_term, mask)["bias_%"],
            }
    return pd.DataFrame(rows).T.rename_axis(["last 10 days of", "equipment"])


# --- cities the model has never seen ----------------------------------------------------


def unseen_cities(labeled: pd.DataFrame, windows: dict[str, Split]) -> pd.DataFrame:
    """Hides random cities from training and scores the loads that touch exactly one of them."""
    no_location = tuple(block for block in ALL_BLOCKS if block != "location")
    models: dict[str, ModelFactory] = {
        "Rate model": RateModel,
        "Rate model without location": lambda market: RateModel(market, blocks=no_location),
        "Boosted trees": lambda market: BoostedTrees(market, use_quote_signal=False),
    }
    cities = np.sort(labeled["pickup"].unique())
    rows = []
    for split in windows.values():
        for draw in range(HIDDEN_CITY_DRAWS):
            hidden = np.random.default_rng(draw).choice(cities, HIDDEN_CITIES, replace=False)
            touched = hidden_ends(split.test, hidden)
            for name, make in models.items():
                predicted = without_cities(split, hidden).predict(make)
                for load_type, ends in {"known cities": 0, "one hidden city": 1}.items():
                    result = split.score(predicted, (touched == ends) & split.genuine)
                    rows.append({"model": name, "loads touch": load_type, **result})
    table = pd.DataFrame(rows).groupby(["model", "loads touch"], sort=False)
    return table[["mape_%", "mae_$", "bias_%"]].mean()


def southern_cities(labeled: pd.DataFrame, windows: dict[str, Split]) -> pd.DataFrame:
    """Hides the southernmost cities, to test the location curve outside its training range."""
    south = city_coordinates(labeled)["lat"].nsmallest(SOUTHERN_CITIES).index
    rows = {}
    for window, split in windows.items():
        predicted = without_cities(split, south).predict(RateModel)
        touches_one = (hidden_ends(split.test, south) == 1) & split.genuine
        touches_farthest = touches_one & (hidden_ends(split.test, south[:1]) == 1)
        rows[window] = {
            "touches one of them, mape_%": split.score(predicted, touches_one)["mape_%"],
            f"touches {south[0]}, mape_%": split.score(predicted, touches_farthest)["mape_%"],
        }
    return with_mean(pd.DataFrame(rows).T)


def without_cities(split: Split, hidden) -> Split:
    return replace(split, train=split.train[hidden_ends(split.train, hidden) == 0])


def hidden_ends(loads: pd.DataFrame, hidden) -> np.ndarray:
    ends = loads["pickup"].isin(hidden).astype(int) + loads["delivery"].isin(hidden).astype(int)
    return ends.to_numpy()


# --- does the result hang on the choices made? ------------------------------------------


def monthly_windows(labeled: pd.DataFrame) -> pd.DataFrame:
    """Six overlapping two-month windows, one starting each month, instead of three."""
    rows = {
        window: split.score(split.predict(RateModel), split.genuine)
        for window, split in forward_splits(labeled, MONTHLY_WINDOWS).items()
    }
    return with_mean(pd.DataFrame(rows).T[["mape_%", "bias_%"]])


def sensitivity(labeled: pd.DataFrame, to_price: pd.DataFrame, windows: dict[str, Split]):
    """Changes one hand-picked setting at a time.

    Shows the forward error and how far the submitted November and December levels would move.
    """
    market = MarketCalendar.from_loads(labeled, to_price)
    month = to_price["date"].dt.month.to_numpy()
    submitted = RateModel(market).fit(labeled).predict(to_price)

    changes = [("submitted settings", "", {})]
    changes += [(name, value, {name: value}) for name, values in SETTING_CHANGES.items()
                for value in values]
    rows = {}
    for name, value, change in changes:
        make = partial(RateModel, settings=replace(SUBMITTED, **change))
        scores = [split.score(split.predict(make), split.genuine) for split in windows.values()]
        moved = 100 * (make(market).fit(labeled).predict(to_price) / submitted - 1)
        rows[name, str(value)] = {
            "forward mape_%": np.mean([s["mape_%"] for s in scores]),
            "Nov level change_%": moved[month == 11].mean(),
            "Dec level change_%": moved[month == 12].mean(),
        }
    return pd.DataFrame(rows).T.rename_axis(["setting", "value"])


def break_threshold(labeled: pd.DataFrame, to_price: pd.DataFrame) -> pd.DataFrame:
    """Which breaks are found if the cut-off for a jump in market_index is moved."""
    daily_index = MarketCalendar.from_loads(labeled, to_price).daily_index
    rows = {}
    for threshold in (5, 10, 20, 30):
        regime = detect_regimes(daily_index, threshold)
        breaks = regime.index[regime.diff() > 0]
        rows[threshold] = {"breaks found": " ".join(breaks.strftime("%Y-%m-%d"))}
    return pd.DataFrame(rows).T.rename_axis("robust standard deviations")


def forecast_stability(labeled: pd.DataFrame, to_price: pd.DataFrame) -> pd.DataFrame:
    """How far the submitted price level moves if the model learns from less history."""
    market = MarketCalendar.from_loads(labeled, to_price)
    submitted = RateModel(market).fit(labeled).predict(to_price)
    month = to_price["date"].dt.strftime("%b")
    rows = {}
    for first_day in ("2025-04-01", "2025-06-01"):
        recent = labeled[labeled["date"] >= first_day]
        change = 100 * (RateModel(market).fit(recent).predict(to_price) / submitted - 1)
        rows[f"trained from {first_day}"] = pd.Series(change).groupby(month.to_numpy()).mean()
    return pd.DataFrame(rows).T[["Nov", "Dec"]].rename_axis("mean change %")


def with_mean(table: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Adds a row with the average over the windows."""
    columns = columns or list(table.columns)
    table.loc["mean", columns] = table[columns].mean()
    return table.rename_axis("window")


if __name__ == "__main__":
    main()
