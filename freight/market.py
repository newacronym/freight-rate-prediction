"""The market calendar: what the market was doing on each date.

market_index has three parts: a weekly cycle, a slow seasonal swing, and a few abrupt level
shifts. The shifts matter because rates move by more than the index alone explains when one
happens. They are visible in the index itself, so they can be found without any rates, and
that includes the period being predicted.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# A day-to-day move this many robust standard deviations wide starts a new regime.
JUMP_THRESHOLD = 10.0


@dataclass(frozen=True)
class MarketCalendar:
    """Daily market index and regime number, indexed by date."""

    daily_index: pd.Series
    regime: pd.Series

    @classmethod
    def from_loads(cls, *frames: pd.DataFrame) -> MarketCalendar:
        loads = pd.concat([frame[["date", "market_index"]] for frame in frames])
        daily_index = loads.groupby("date")["market_index"].mean().sort_index()
        return cls(daily_index=daily_index, regime=detect_regimes(daily_index))

    def up_to(self, day: pd.Timestamp) -> MarketCalendar:
        """The calendar as it stood on that day, built from no later date."""
        known = self.daily_index.loc[:day]
        return MarketCalendar(daily_index=known, regime=detect_regimes(known))

    def regime_starts(self) -> list[pd.Timestamp]:
        return list(self.regime.index[self.regime.diff() > 0])


def detect_regimes(daily_index: pd.Series, threshold: float = JUMP_THRESHOLD) -> pd.Series:
    """Number the market regimes 0, 1, 2, ... by finding abrupt shifts in the daily index."""
    jumps = remove_weekly_cycle(daily_index).diff().dropna()
    centred = jumps - jumps.median()
    robust_sd = 1.4826 * centred.abs().median()
    is_break = centred.abs() > threshold * robust_sd
    return is_break.reindex(daily_index.index, fill_value=False).cumsum().rename("regime")


def remove_weekly_cycle(daily_index: pd.Series) -> pd.Series:
    """Subtract the typical weekday offset. Medians keep the level shifts from distorting it."""
    offset_from_week = daily_index - daily_index.rolling(7, center=True).mean()
    weekday = daily_index.index.dayofweek
    return daily_index - offset_from_week.groupby(weekday).transform("median")
