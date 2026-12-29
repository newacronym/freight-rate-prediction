"""Train on every labeled load and write both prediction files.

    python train_predict.py

Writes validation_predictions.csv and fills predicted_rate in data/december_chart_inputs.csv.
"""

from __future__ import annotations

import pandas as pd

from freight.data import (
    DECEMBER_FILE,
    ROOT,
    TEMPLATE_FILE,
    TRAIN_FILE,
    VALIDATION_FILE,
    city_coordinates,
    load_loads,
)
from freight.market import MarketCalendar
from freight.model import RateModel

PREDICTIONS_FILE = ROOT / "validation_predictions.csv"


def main() -> None:
    predictions, december = build_submission()
    predictions.to_csv(PREDICTIONS_FILE, index=False)
    print(f"Wrote {PREDICTIONS_FILE.relative_to(ROOT)} ({len(predictions):,} loads)")
    december.to_csv(DECEMBER_FILE, index=False)
    print(f"Filled {DECEMBER_FILE.relative_to(ROOT)} ({len(december)} days)")


def build_submission() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trains the model and returns both completed files, without writing them."""
    labeled = load_loads(TRAIN_FILE)
    to_price = load_loads(VALIDATION_FILE)
    model = RateModel(MarketCalendar.from_loads(labeled, to_price)).fit(labeled)
    print(f"Trained on {len(labeled) - len(model.corrupted_):,} loads "
          f"({len(model.corrupted_)} corrupted rates left out)")
    cities = city_coordinates(labeled, to_price)
    return predict_validation(model, to_price), predict_december(model, cities)


def predict_validation(model: RateModel, to_price: pd.DataFrame) -> pd.DataFrame:
    """Fills the template, keeping its load order."""
    rates = pd.Series(model.predict(to_price), index=to_price["load_id"])
    template = pd.read_csv(TEMPLATE_FILE)
    template["predicted_rate"] = template["load_id"].map(rates).round(2)
    return template


def predict_december(model: RateModel, cities: pd.DataFrame) -> pd.DataFrame:
    """Prices the fixed lane for each December day.

    The chart inputs have no coordinates or market_index. Coordinates come from the city, and
    market_index is the average of the validation loads moving on the same date.
    """
    december = pd.read_csv(DECEMBER_FILE)
    loads = december.assign(date=pd.to_datetime(december["date"]))
    loads["market_index"] = loads["date"].map(model.market.daily_index)
    for end in ("pickup", "delivery"):
        loads[f"{end}_lat"] = loads[end].map(cities["lat"])
        loads[f"{end}_lon"] = loads[end].map(cities["lon"])
    december["predicted_rate"] = model.predict(loads).round(2)
    return december


if __name__ == "__main__":
    main()
