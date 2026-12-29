"""Loading, checking and label-free cleaning, shared by training and prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_FILE = DATA_DIR / "train_test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEMPLATE_FILE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"

COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
REQUIRED_COLUMNS = [
    "load_id", "pickup", "delivery", *COORDINATES,
    "distance", "equipment", "weight", "date", "market_index",
]


def load_loads(path: Path) -> pd.DataFrame:
    """Read a loads file, check it, and repair what can be fixed without the rate."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Put the provided CSV files in {DATA_DIR}/")
    loads = pd.read_csv(path)
    check_loads(loads, path.name)
    return clean(loads.assign(date=pd.to_datetime(loads["date"], format="ISO8601")))


def check_loads(loads: pd.DataFrame, name: str) -> None:
    """Stop with a readable message on input the model could not price sensibly.

    Missing weights and market_index values are expected, so clean() and the model handle them.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in loads]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")

    dates = pd.to_datetime(loads["date"], format="ISO8601", errors="coerce")
    limits = pd.Series({column: 90 if column.endswith("lat") else 180 for column in COORDINATES})
    problems = {
        "repeated load_id": loads["load_id"].duplicated(),
        "missing city": loads[["pickup", "delivery"]].isna().any(axis=1),
        "missing or unreadable date": dates.isna(),
        "distance missing or not positive": ~(loads["distance"] > 0),
        "coordinates missing or off the map": ~(loads[COORDINATES].abs() <= limits).all(axis=1),
    }
    if "posted_rate" in loads:
        problems["posted_rate missing or not positive"] = ~(loads["posted_rate"] > 0)
    found = [f"{problem} ({rows.sum()} rows)" for problem, rows in problems.items() if rows.any()]
    if found:
        raise ValueError(f"{name}: {'; '.join(found)}")


def clean(loads: pd.DataFrame) -> pd.DataFrame:
    """Repair weights and fill gaps in market_index.

    * Some weights are negative. Their magnitudes follow the same distribution as the
      positive ones and they price the same once the sign is dropped, so they are treated as
      sign errors, not as a different kind of load.
    * Missing weights stay missing here; the model imputes them and adds a flag.
    * market_index is almost entirely a daily value (within-day sd is 0.025), so a gap is
      filled with the average of the other loads on that date. A date with no value at all is
      interpolated from the dates around it. That does not happen in the provided files.
    """
    out = loads.copy()
    out["weight"] = out["weight"].abs()
    daily_mean = out.groupby("date")["market_index"].mean()
    daily_mean = daily_mean.interpolate(method="time", limit_direction="both")
    out["market_index"] = out["market_index"].fillna(out["date"].map(daily_mean))
    return out


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One latitude/longitude per city, for inputs that only carry city names."""
    ends = [
        frame[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for frame in frames
        for end in ("pickup", "delivery")
    ]
    return pd.concat(ends).drop_duplicates("city").set_index("city").sort_index()
