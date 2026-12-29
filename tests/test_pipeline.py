"""Fast checks on the parts where a silent mistake would hurt the predictions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freight import model as model_module
from freight.backtest import Split
from freight.data import DECEMBER_FILE, TEMPLATE_FILE, check_loads, clean
from freight.features import EQUIPMENT, days_to_quarter_end
from freight.market import MarketCalendar
from freight.model import RateModel, shrunken_means
from train_predict import PREDICTIONS_FILE, build_submission

CITIES = pd.DataFrame(
    {"lat": np.linspace(29, 44, 12), "lon": np.linspace(-120, -72, 12)[::-1]},
    index=[f"City {i}" for i in range(12)],
)
BREAK_DAY = pd.Timestamp("2025-05-10")


def make_loads(start: str, end: str, per_day: int = 60, seed: int = 0) -> pd.DataFrame:
    """Loads priced by a known formula, plus 1% noise.

    The formula has a weekly market cycle, a level shift, a trend, and city effects that are a
    smooth function of latitude.
    """
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.date_range(start, end)).repeat(per_day).reset_index(drop=True)
    n = len(dates)
    ends = np.array([rng.choice(len(CITIES), 2, replace=False) for _ in range(n)])
    pickup, delivery = CITIES.index[ends[:, 0]], CITIES.index[ends[:, 1]]
    index = 1 + 0.1 * np.sin(2 * np.pi * dates.dt.dayofweek / 7) + 0.12 * (dates >= BREAK_DAY)
    loads = pd.DataFrame(
        {
            "load_id": [f"L{i}" for i in range(n)],
            "pickup": pickup,
            "delivery": delivery,
            "pickup_lat": CITIES["lat"].loc[pickup].to_numpy(),
            "pickup_lon": CITIES["lon"].loc[pickup].to_numpy(),
            "delivery_lat": CITIES["lat"].loc[delivery].to_numpy(),
            "delivery_lon": CITIES["lon"].loc[delivery].to_numpy(),
            "distance": rng.uniform(100, 3000, n),
            "equipment": rng.choice(EQUIPMENT, n),
            "weight": rng.uniform(10_000, 45_000, n),
            "date": dates,
            "market_index": index + rng.normal(0, 0.02, n),
            "quote_signal": rng.normal(2, 0.2, n),
        }
    )
    days = (dates - pd.Timestamp("2025-01-01")).dt.days
    loads["true_rate"] = loads["distance"] * np.exp(
        2.6
        - 0.3 * np.log(loads["distance"])
        + loads["equipment"].map({"Dry Van": 0.0, "Reefer": 0.12, "Flatbed": 0.07})
        + 3e-6 * loads["weight"]
        + 0.05 * np.cos((loads["pickup_lat"] - 36) / 3)
        + 0.05 * np.cos((loads["delivery_lat"] - 36) / 3)
        + 0.12 * loads["market_index"]
        + 2e-4 * days
    )
    loads["posted_rate"] = loads["true_rate"] * np.exp(rng.normal(0, 0.01, n))
    return loads


def corrupt_some_rates(loads: pd.DataFrame) -> tuple[pd.DataFrame, pd.Index]:
    """Multiplies 1.5% of the rates by 4 or by a quarter, like the errors in the real data."""
    loads = loads.copy()
    broken = loads.sample(frac=0.015, random_state=1).index
    loads.loc[broken[::2], "posted_rate"] *= 4
    loads.loc[broken[1::2], "posted_rate"] *= 0.25
    return loads, broken


@pytest.fixture(scope="module")
def loads() -> pd.DataFrame:
    return make_loads("2025-02-01", "2025-08-31")


@pytest.fixture(scope="module")
def market(loads) -> MarketCalendar:
    return MarketCalendar.from_loads(loads)


def test_clean_repairs_weight_sign_and_market_index_gaps():
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02"]),
            "weight": [-32_000.0, np.nan, 20_000.0],
            "market_index": [0.9, np.nan, 1.1],
        }
    )
    cleaned = clean(raw)
    assert cleaned["weight"].iloc[0] == 32_000
    assert np.isnan(cleaned["weight"].iloc[1])
    assert cleaned["market_index"].tolist() == [0.9, 0.9, 1.1]


def test_date_without_any_market_index_is_filled_from_its_neighbours():
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03"]),
            "weight": 20_000.0,
            "market_index": [0.9, np.nan, np.nan, 1.1],
        }
    )
    np.testing.assert_allclose(clean(raw)["market_index"], [0.9, 1.0, 1.0, 1.1])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("distance", 0.0, "distance"),
        ("pickup_lat", np.nan, "coordinates"),
        ("delivery_lon", 500.0, "coordinates"),
        ("date", "not a date", "date"),
        ("pickup", None, "city"),
        ("posted_rate", -5.0, "posted_rate"),
        ("load_id", "L1", "load_id"),
    ],
)
def test_bad_input_is_reported_before_modelling(loads, column, value, message):
    sample = loads.head(20).astype({"date": object})
    check_loads(sample, "loads.csv")
    sample.loc[sample.index[0], column] = value
    with pytest.raises(ValueError, match=rf"loads\.csv: .*{message}.*\(1 rows\)"):
        check_loads(sample, "loads.csv")


def test_missing_column_is_named(loads):
    with pytest.raises(ValueError, match="market_index"):
        check_loads(loads.drop(columns="market_index"), "loads.csv")


def test_days_to_quarter_end():
    dates = pd.Series(pd.to_datetime(["2025-03-31", "2025-04-01", "2025-12-30", "2025-12-31"]))
    assert days_to_quarter_end(dates).tolist() == [0, 90, 1, 0]


def test_regime_break_is_found_and_weekly_cycle_is_not(market):
    assert market.regime_starts() == [BREAK_DAY]


def test_regime_break_is_found_on_the_day_it_happens(market):
    assert market.up_to(BREAK_DAY - pd.offsets.Day(1)).regime_starts() == []
    assert market.up_to(BREAK_DAY).regime_starts() == [BREAK_DAY]


def test_forecast_is_accurate_despite_corrupted_training_rates(loads, market):
    train, broken = corrupt_some_rates(loads[loads["date"] <= "2025-06-30"])
    future = loads[loads["date"] > "2025-06-30"]

    model = RateModel(market).fit(train)

    assert set(model.corrupted_) == set(broken)
    error = np.abs(model.predict(future) / future["true_rate"] - 1)
    assert error.mean() < 0.005


def test_screening_that_never_settles_stops_with_an_error(loads, market, monkeypatch):
    broken_loads, _ = corrupt_some_rates(loads)
    monkeypatch.setattr(model_module, "MAX_SCREENING_ROUNDS", 1)
    with pytest.raises(RuntimeError, match="did not settle"):
        RateModel(market).fit(broken_loads)


def test_scoring_flags_corrupted_rates_without_the_rate_model(loads, monkeypatch):
    test, broken = corrupt_some_rates(loads[loads["date"] > "2025-06-30"])
    monkeypatch.setattr(RateModel, "fit", lambda *_: pytest.fail("the rate model was used"))
    split = Split.between(loads[loads["date"] <= "2025-06-30"], test)
    assert set(test.index[~split.genuine]) == set(broken)


def test_nothing_after_the_test_period_reaches_a_split(loads):
    train = loads[loads["date"] <= "2025-04-30"]
    test = loads[(loads["date"] > "2025-04-30") & (loads["date"] <= "2025-06-30")]
    assert Split.between(train, test).market.daily_index.index.max() == pd.Timestamp("2025-06-30")


def test_city_missing_from_training_is_priced_from_its_coordinates(loads, market):
    touches = (loads["pickup"] == "City 5") | (loads["delivery"] == "City 5")
    model = RateModel(market).fit(loads[~touches])
    error = np.abs(model.predict(loads[touches]) / loads.loc[touches, "true_rate"] - 1)
    assert error.mean() < 0.01


def test_quote_signal_is_not_used(loads, market):
    model = RateModel(market).fit(loads.drop(columns="quote_signal"))
    scrambled = loads.assign(quote_signal=99.0)
    np.testing.assert_array_equal(
        model.predict(loads.drop(columns="quote_signal")), model.predict(scrambled)
    )


def test_lanes_with_little_history_are_shrunk_more():
    rng = np.random.default_rng(0)
    sizes = {f"lane {i}": 40 if i % 2 else 2 for i in range(200)}
    lanes = pd.Series([lane for lane, size in sizes.items() for _ in range(size)])
    effect = lanes.map({lane: rng.normal(0, 0.01) for lane in sizes})
    residual = effect + rng.normal(0, 0.015, len(lanes))
    raw = residual.groupby(lanes).mean()
    kept = (shrunken_means(residual, lanes) / raw).groupby(raw.index.map(sizes)).first()
    assert 0 < kept[2] < kept[40] < 1


def test_submission_files_are_complete_and_match_a_fresh_run():
    predictions, december = build_submission()
    assert list(predictions.columns) == ["load_id", "predicted_rate"]
    assert predictions["load_id"].equals(pd.read_csv(TEMPLATE_FILE)["load_id"])
    assert len(december) == 31
    for fresh, file in ((predictions, PREDICTIONS_FILE), (december, DECEMBER_FILE)):
        assert (fresh["predicted_rate"] > 0).all()
        # One cent of tolerance, because rounding can differ between machines.
        pd.testing.assert_frame_equal(fresh, pd.read_csv(file), rtol=0, atol=0.011)
