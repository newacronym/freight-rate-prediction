"""The evidence behind the modelling choices.

    python -m freight.explore

Writes the data-quality and quote_signal tables to reports/tables/ and the figures to
reports/figures/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from freight.backtest import FORWARD_WINDOWS, REPORTS, Split, forward_errors, forward_splits, save
from freight.baselines import boosting, tree_features
from freight.data import TRAIN_FILE, VALIDATION_FILE, load_loads
from freight.features import EQUIPMENT
from freight.market import MarketCalendar, remove_weekly_cycle
from freight.model import RateModel
from freight.robustness import after_unforeseen_break

FIGURES = REPORTS / "figures"

INK, SECONDARY_INK, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
SERIES = dict(zip(EQUIPMENT, (BLUE, ORANGE, AQUA)))
LAST_LABELED_DAY = pd.Timestamp("2025-10-31")
FORECAST_START = pd.Timestamp("2025-11-01")
YEAR_END = pd.Timestamp("2025-12-31")
HOLIDAYS = {
    "Martin Luther King Jr. Day": "2025-01-20",
    "Presidents' Day": "2025-02-17",
    "Memorial Day": "2025-05-26",
    "Juneteenth": "2025-06-19",
    "Independence Day": "2025-07-04",
    "Labor Day": "2025-09-01",
    "Columbus Day": "2025-10-13",
}


def main() -> None:
    raw_labeled = pd.read_csv(TRAIN_FILE)
    raw_to_price = pd.read_csv(VALIDATION_FILE)
    labeled = load_loads(TRAIN_FILE)
    to_price = load_loads(VALIDATION_FILE)
    market = MarketCalendar.from_loads(labeled, to_price)
    model = RateModel(market).fit(labeled)

    save("data_quality", data_quality(raw_labeled, raw_to_price, model))
    save("corrupted_rates", corrupted_rate_evidence(labeled, model))
    save("corrupted_pattern", corrupted_rate_pattern(labeled, model))
    save("time_effects", time_effects(model))
    save("lane_effects", lane_effects(labeled, model))
    save("gap_checks", gap_checks(raw_labeled, labeled, model))
    signal = quote_signal_by_month(labeled, to_price, model)
    save("quote_signal_by_month", signal)

    FIGURES.mkdir(parents=True, exist_ok=True)
    set_style()
    plot_quote_signal(signal)
    plot_time_structure(labeled, model)
    plot_forward_errors(forward_splits(labeled))
    plot_validation_windows()
    print(f"\nFigures written to {FIGURES}")


def data_quality(raw_labeled: pd.DataFrame, raw_to_price: pd.DataFrame, model: RateModel):
    known_cities = set(raw_labeled["pickup"]) | set(raw_labeled["delivery"])

    def count(loads: pd.DataFrame) -> dict[str, int]:
        new_city = ~loads["pickup"].isin(known_cities) | ~loads["delivery"].isin(known_cities)
        return {
            "loads": len(loads),
            "duplicate load_id": loads["load_id"].duplicated().sum(),
            "negative weight": (loads["weight"] < 0).sum(),
            "missing weight": loads["weight"].isna().sum(),
            "missing market_index": loads["market_index"].isna().sum(),
            "touches a city not in training": new_city.sum(),
        }

    table = pd.DataFrame({"train_test": count(raw_labeled), "validation": count(raw_to_price)})
    table.loc["corrupted posted_rate", "train_test"] = len(model.corrupted_)
    return table.rename_axis("count")


def corrupted_rate_evidence(labeled: pd.DataFrame, model: RateModel) -> pd.DataFrame:
    """Actual rate as a multiple of the expected one. The gap between groups is the evidence."""
    ratio = labeled["posted_rate"] / model.predict(labeled)
    corrupted = labeled.index.isin(model.corrupted_)
    groups = {
        "too low": ratio[corrupted & (ratio < 1)],
        "genuine": ratio[~corrupted],
        "too high": ratio[corrupted & (ratio > 1)],
    }
    return pd.DataFrame(
        {name: {"loads": len(g), "min": g.min(), "median": g.median(), "max": g.max()}
         for name, g in groups.items()}
    ).T.rename_axis("actual / expected")


def corrupted_rate_pattern(labeled: pd.DataFrame, model: RateModel) -> pd.DataFrame:
    """Does anything about a load say that its rate will be corrupted?

    A gradient-boosted classifier gets the load's other features. A cross-validated area under
    the ROC curve of 0.5 is a coin flip.
    """
    corrupted = pd.Series(labeled.index.isin(model.corrupted_), index=labeled.index)
    classifier = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, random_state=0)
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    features = tree_features(labeled, use_quote_signal=True)
    chance = cross_val_predict(classifier, features, corrupted, cv=folds, method="predict_proba")
    by_month = 100 * corrupted.groupby(labeled["date"].dt.month).mean()
    by_equipment = 100 * corrupted.groupby(labeled["equipment"]).mean()
    findings = {
        "area under the ROC curve": roc_auc_score(corrupted, chance[:, 1]),
        "lowest share in a month, %": by_month.min(),
        "highest share in a month, %": by_month.max(),
        "lowest share for an equipment type, %": by_equipment.min(),
        "highest share for an equipment type, %": by_equipment.max(),
    }
    return pd.DataFrame({"value": findings}).rename_axis("corrupted rates")


def time_effects(model: RateModel) -> pd.DataFrame:
    """The fitted time effects as percentage changes in the rate."""
    # On the last day of a quarter all the ramps equal 1, so the full surge is their sum.
    surge = model.coefficients("quarter_end").reshape(len(EQUIPMENT), -1).sum(axis=1)
    effects = {
        "trend, per month": model.coefficients("trend")[0] / 12,
        "market_index up by 0.1": model.coefficients("market_index")[0] * 0.1,
        **{f"last day of the quarter, {name}": s for name, s in zip(EQUIPMENT, surge)},
    }
    change = {name: 100 * (np.exp(effect) - 1) for name, effect in effects.items()}
    return pd.DataFrame({"change in rate %": change}).rename_axis("effect")


def lane_effects(labeled: pd.DataFrame, model: RateModel) -> pd.DataFrame:
    """How much of its own average each lane keeps after shrinking, by number of loads."""
    genuine = labeled.drop(index=model.corrupted_)
    lanes = genuine["pickup"] + " > " + genuine["delivery"]
    kept = lanes.map(model.lane_effect_)
    # What is left over once every shared effect is taken out, before any lane effect.
    leftover = np.log(genuine["posted_rate"] / model.predict(genuine)) + kept
    per_lane = pd.DataFrame({"leftover": leftover, "kept": kept}).groupby(lanes).mean()
    loads = lanes.value_counts().reindex(per_lane.index)
    share = 100 * (per_lane["kept"] / per_lane["leftover"]).groupby(loads).median()
    findings = {
        "lanes": len(per_lane),
        "median loads per lane": loads.median(),
        "most loads on a lane": loads.max(),
        "typical size of a lane effect, %": 100 * model.lane_effect_.std(),
        **{f"share kept with {n} loads, %": share[n] for n in (2, 10, 20)},
    }
    return pd.DataFrame({"value": findings}).rename_axis("lane effects")


def gap_checks(raw_labeled: pd.DataFrame, labeled: pd.DataFrame, model: RateModel):
    """Average gap between actual and expected rates for groups the model could get wrong.

    A gap near zero means the repair fits, or that no holiday effect shows in these months.
    """
    genuine = ~labeled.index.isin(model.corrupted_)
    gap = 100 * (labeled["posted_rate"] / model.predict(labeled) - 1)
    groups = {
        "negative weight, sign dropped": raw_labeled["weight"] < 0,
        "missing weight": raw_labeled["weight"].isna(),
        "missing market_index": raw_labeled["market_index"].isna(),
        **{name: labeled["date"] == day for name, day in HOLIDAYS.items()},
    }
    rows = {name: gap[genuine & mask].agg(["size", "mean", "sem"]) for name, mask in groups.items()}
    table = pd.DataFrame(rows).T.set_axis(["loads", "gap_%", "standard_error_%"], axis=1)
    return table.rename_axis("group")


def quote_signal_by_month(labeled: pd.DataFrame, to_price: pd.DataFrame, model: RateModel):
    """Does quote_signal say anything about the rate, month by month? Rank correlations.

    The expected rate comes from a model that never sees quote_signal, so the check can also be
    run for November and December, where there are no labels. "R2 given the load" looks for
    patterns a correlation would miss: how much of quote_signal the other features explain.

    The link is with the rate per mile. Against the total rate it is weaker and has the opposite
    sign, because longer trips cost more in total but less per mile.
    """
    rows = {}
    for loads in (labeled.drop(index=model.corrupted_), to_price):
        expected = pd.Series(model.predict(loads) / loads["distance"], index=loads.index)
        for month, group in loads.groupby(loads["date"].dt.month):
            signal = group["quote_signal"]
            row = {
                "loads": len(group),
                "with expected rate": signal.corr(expected[group.index], method="spearman"),
                "R2 given the load": explained_by_load(group),
            }
            if "posted_rate" in group:
                actual = group["posted_rate"] / group["distance"]
                row["with actual rate"] = signal.corr(actual, method="spearman")
                row["with actual total"] = signal.corr(group["posted_rate"], method="spearman")
            rows[month] = row
    return pd.DataFrame(rows).T.rename_axis("month")


def explained_by_load(loads: pd.DataFrame) -> float:
    """Cross-validated R2 of quote_signal predicted from everything else about the load."""
    folds = KFold(5, shuffle=True, random_state=0)
    features = tree_features(loads, use_quote_signal=False)
    predicted = cross_val_predict(boosting(max_iter=120), features, loads["quote_signal"], cv=folds)
    return r2_score(loads["quote_signal"], predicted)


# --- figures ------------------------------------------------------------------------


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": SECONDARY_INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": SECONDARY_INK,
            "ytick.color": SECONDARY_INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "figure.dpi": 220,
        }
    )


def plot_quote_signal(signal: pd.DataFrame) -> None:
    values = signal["with expected rate"]
    figure, axis = plt.subplots(figsize=(7.2, 2.7))
    colors = [BLUE if v > 0.1 else RED if v < -0.1 else BASELINE for v in values]
    axis.axvspan(10.5, 12.5, color="#f4f4f4", zorder=0)
    axis.bar(values.index, values, width=0.5, color=colors)
    axis.axhline(0, color=BASELINE, linewidth=1)
    for month in values.index[values.abs() < 0.1]:
        label = f"{values[month]:.2f}".replace("-", "\N{MINUS SIGN}")
        axis.text(month, 0.06, label, ha="center", color=INK)
    axis.text(11.5, 0.88, "to predict", ha="center", color=SECONDARY_INK)
    axis.set_xticks(values.index, [pd.Timestamp(2025, m, 1).strftime("%b") for m in values.index])
    axis.set_xlim(0.5, 12.5)
    axis.set_ylim(-1.1, 1.1)
    axis.set_yticks([-1, -0.5, 0, 0.5, 1])
    axis.set_ylabel("Rank correlation")
    axis.grid(axis="y")
    axis.set_title(
        "quote_signal vs expected rate per mile: the sign flips, and Nov-Dec show no link"
    )
    finish(figure, "quote_signal.png")


def plot_time_structure(labeled: pd.DataFrame, model: RateModel) -> None:
    """The fitted rate of one fixed load over time, with the weekly cycle removed.

    Each dot is the line plus that day's average gap between actual and expected rates. That
    adjusts for the mix of loads on the day, but it ties the dots to the model. The independent
    check is plot_forward_errors().
    """
    dates = model.market.daily_index.index
    smooth_index = remove_weekly_cycle(model.market.daily_index)
    typical = labeled.iloc[[0]].drop(columns="market_index")
    genuine = labeled.drop(index=model.corrupted_)
    actual_to_expected = genuine["posted_rate"] / model.predict(genuine)

    figure, axis = plt.subplots(figsize=(7.2, 3.3))
    axis.axvspan(FORECAST_START, YEAR_END, color="#f4f4f4", zorder=0)
    for equipment, color in SERIES.items():
        same_load = typical.loc[typical.index.repeat(len(dates))].assign(
            date=dates, market_index=smooth_index.to_numpy(), equipment=equipment
        )
        level = pd.Series(model.predict(same_load), index=dates)
        level = 100 * (level / level.iloc[0] - 1)
        rows = genuine["equipment"] == equipment
        daily_miss = 100 * (actual_to_expected[rows].groupby(genuine["date"][rows]).mean() - 1)
        observed = level.loc[daily_miss.index] + daily_miss
        axis.scatter(observed.index, observed, s=4, color=color, alpha=0.35, linewidths=0)
        known, forecast = level[dates < FORECAST_START], level[dates >= FORECAST_START]
        axis.plot(known, color=color, linewidth=1.8)
        axis.plot(forecast, color=color, linewidth=1.8, linestyle=(0, (4, 1.5)))
        axis.annotate(
            f"{equipment} {level.iloc[-1]:+.0f}%",
            (dates[-1], level.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
        )
    axis.text(
        FORECAST_START + (YEAR_END - FORECAST_START) / 2, 19.3, "forecast",
        ha="center", color=SECONDARY_INK,
    )
    axis.set_xlim(dates[0], YEAR_END)
    axis.set_ylim(-2, 21)
    axis.set_yticks([0, 5, 10, 15, 20])
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
    axis.set_ylabel("Rate vs 1 January, same load")
    axis.grid(axis="y")
    axis.set_title("Rates drift up, shift with the market, and surge into every quarter end")
    finish(figure, "time_structure.png")


def plot_forward_errors(windows: dict[str, Split]) -> None:
    """Each day's bias in the forward windows, always predicted from the past."""
    errors = forward_errors(windows)
    after_break = np.concatenate([after_unforeseen_break(split) for split in windows.values()])
    keep = errors["genuine"].to_numpy()
    daily = errors[keep].groupby([after_break[keep], "date"])["error_pct"].mean()

    figure, axis = plt.subplots(figsize=(7.2, 2.5))
    axis.axhline(0, color=BASELINE, linewidth=1)
    for shifted, color in {False: BLUE, True: ORANGE}.items():
        axis.scatter(daily[shifted].index, daily[shifted], s=11, color=color, linewidths=0)
    for window, (train_end, _) in FORWARD_WINDOWS.items():
        train_end = pd.Timestamp(train_end)
        start = train_end + pd.offsets.Day(1)
        axis.axvline(start, color=BASELINE, linewidth=0.8, linestyle=(0, (3, 3)))
        axis.text(
            start + pd.offsets.Day(2), 2.62, f"{window}, trained to {train_end.day} {train_end:%b}",
            color=SECONDARY_INK, va="center",
        )
    axis.text(pd.Timestamp("2025-08-12"), 0.57, "after the 25 July shift", ha="center")
    axis.text(pd.Timestamp("2025-10-31"), -0.73, "after the 3 October shift", ha="right")
    axis.set_xlim(pd.Timestamp("2025-05-01"), pd.Timestamp("2025-11-01"))
    axis.set_ylim(-2.5, 3)
    axis.set_yticks([-2, -1, 0, 1, 2])
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
    axis.set_ylabel("Daily bias")
    axis.grid(axis="y")
    axis.set_title("On unseen months, daily bias stays near zero until the market shifts")
    finish(figure, "forward_errors.png")


def plot_validation_windows() -> None:
    figure, axis = plt.subplots(figsize=(7.2, 2.1))
    start = pd.Timestamp("2025-01-01")
    spans = [(name, pd.Timestamp(a), pd.Timestamp(b), "score", BLUE)
             for name, (a, b) in FORWARD_WINDOWS.items()]
    spans.append(("Submission", LAST_LABELED_DAY, YEAR_END, "predict", ORANGE))
    gap = pd.offsets.Hour(36)
    for row, (_, train_end, end, action, color) in enumerate(spans):
        axis.barh(row, train_end - start, left=start, height=0.5, color="#dcdcdc")
        axis.barh(row, end - train_end - gap, left=train_end + gap, height=0.5, color=color)
        axis.text(start + (train_end - start) / 2, row, "train", ha="center", va="center")
        middle = train_end + (end - train_end) / 2
        axis.text(middle, row, action, ha="center", va="center", color="white", fontweight="bold")
    axis.set_yticks(range(len(spans)), [name for name, *_ in spans])
    axis.tick_params(axis="y", colors=INK)
    axis.invert_yaxis()
    axis.set_xlim(start, YEAR_END)
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.spines["left"].set_visible(False)
    axis.set_title("Every validation window looks two months ahead, like the real task")
    finish(figure, "validation_windows.png")


def finish(figure: plt.Figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
