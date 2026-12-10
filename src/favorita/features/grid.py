"""Daily-grid helpers: lags and rolling windows count calendar days, not rows.

train.csv has no Dec 25 and transactions.csv skips closed store days, so a
row-based ``shift(7)`` is not "7 days earlier". Every history feature is
computed on a calendar-day grid instead.

``DailyMatrix`` stores one value column as a (day x series) numpy matrix.
Row ``t`` of any matrix derived with a forward-only operation (shift,
rolling, forward fill) depends only on rows ``<= t``, which is what makes the
history features cutoff-safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def to_daily_grid(
    df: pd.DataFrame,
    keys: list[str],
    value_cols: list[str],
    date_col: str = "date",
    end=None,
) -> pd.DataFrame:
    """One row per calendar day per key group, from the group's first date to ``end``.

    ``end`` defaults to the max date of ``df``. Inserted days have NaN values.
    The input is not modified.
    """

    data = df[[*keys, date_col, *value_cols]].copy()
    data[date_col] = pd.to_datetime(data[date_col])
    end = data[date_col].max() if end is None else pd.Timestamp(end)

    starts = data.groupby(keys, observed=True, sort=True)[date_col].min().reset_index()
    n_days = ((end - starts[date_col]).dt.days + 1).clip(lower=0).to_numpy()
    grid = starts.loc[starts.index.repeat(n_days), keys].reset_index(drop=True)
    offsets = np.arange(n_days.sum()) - np.repeat(np.cumsum(n_days) - n_days, n_days)
    grid[date_col] = pd.to_datetime(np.repeat(starts[date_col].to_numpy(), n_days)) + pd.to_timedelta(
        offsets, unit="D"
    )
    data = data.loc[data[date_col] <= end]
    return grid.merge(data, on=[*keys, date_col], how="left")


def mask_after(df: pd.DataFrame, cutoff, cols: Iterable[str], date_col: str = "date") -> pd.DataFrame:
    """Copy of ``df`` with ``cols`` set to NaN on rows dated after ``cutoff``."""

    out = df.copy()
    after = pd.to_datetime(out[date_col]) > pd.Timestamp(cutoff)
    for col in cols:
        if col in out.columns:
            out[col] = out[col].astype("float64")
            out.loc[after, col] = np.nan
    return out


def day_offsets(dates: pd.Series | pd.DatetimeIndex, start: pd.Timestamp) -> np.ndarray:
    """Whole days between ``start`` and each date."""

    delta = pd.to_datetime(pd.Series(np.asarray(dates))) - pd.Timestamp(start)
    return delta.dt.days.to_numpy()


@dataclass
class DailyMatrix:
    """Values of one column on a calendar grid: ``values[day, series]``."""

    start: pd.Timestamp
    n_days: int
    series: pd.DataFrame  # key columns, row i = series i
    values: np.ndarray  # float64, shape (n_days, n_series), NaN = no observation

    @property
    def keys(self) -> list[str]:
        return list(self.series.columns)

    def frame(self, values: np.ndarray | None = None) -> pd.DataFrame:
        return pd.DataFrame(self.values if values is None else values)

    def series_index(self, df: pd.DataFrame) -> np.ndarray:
        """Column index of each row's series (-1 if unknown)."""

        index = pd.MultiIndex.from_frame(self.series)
        return index.get_indexer(pd.MultiIndex.from_frame(df[self.keys]))


def build_daily_matrix(
    df: pd.DataFrame,
    keys: list[str],
    value_col: str,
    date_col: str = "date",
    start=None,
    end=None,
) -> DailyMatrix:
    """Pivot ``df`` to a dense (calendar day x series) float64 matrix."""

    dates = pd.to_datetime(df[date_col])
    start = dates.min() if start is None else pd.Timestamp(start)
    end = dates.max() if end is None else pd.Timestamp(end)
    n_days = int((end - start).days) + 1

    grouped = df.groupby(keys, observed=True, sort=True)
    codes = grouped.ngroup().to_numpy()
    series = grouped.size().reset_index()[keys].reset_index(drop=True)

    rows = day_offsets(dates, start)
    keep = (rows >= 0) & (rows < n_days)
    values = np.full((n_days, len(series)), np.nan, dtype="float64")
    values[rows[keep], codes[keep]] = df[value_col].to_numpy(dtype="float64")[keep]
    return DailyMatrix(start=start, n_days=n_days, series=series, values=values)


def shift_rows(values: np.ndarray, k: int) -> np.ndarray:
    """Row ``t`` of the result is row ``t - k`` of ``values`` (NaN before the start)."""

    out = np.full_like(values, np.nan)
    if k < len(values):
        out[k:] = values[: len(values) - k]
    return out


def history_matrices(
    values: np.ndarray,
    windows: Iterable[int] = (7, 14, 28, 56),
) -> dict[str, np.ndarray]:
    """As-of history stats; row ``t`` uses only rows ``<= t`` (calendar days).

    - ``last``: last observed value (forward fill)
    - ``mean_w``, ``std_w``, ``zero_rate_w``: over the ``w`` days ending at ``t``
    - ``dow_mean_4w``: mean of days ``t, t-7, t-14, t-21``
    - ``days_since_sale``: days since the last day with sales > 0
    """

    frame = pd.DataFrame(values)
    observed = frame.notna()
    zero = frame.eq(0).astype("float64").where(observed)
    out: dict[str, np.ndarray] = {"last": frame.ffill().to_numpy()}
    for window in windows:
        rolling = frame.rolling(int(window), min_periods=1)
        out[f"mean_{window}"] = rolling.mean().to_numpy()
        out[f"std_{window}"] = rolling.std().to_numpy()
        out[f"zero_rate_{window}"] = zero.rolling(int(window), min_periods=1).mean().to_numpy()

    with np.errstate(all="ignore"):
        stacked = np.stack([shift_rows(values, k) for k in (0, 7, 14, 21)])
        count = np.sum(~np.isnan(stacked), axis=0)
        total = np.nansum(stacked, axis=0)
        out["dow_mean_4w"] = np.where(count > 0, total / np.maximum(count, 1), np.nan)

    day = np.arange(len(values), dtype="float64")[:, None]
    last_sale_day = pd.DataFrame(np.where(values > 0, day, np.nan)).ffill().to_numpy()
    out["days_since_sale"] = day - last_sale_day
    return out


def daily_series(
    df: pd.DataFrame,
    value_col: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    date_col: str = "date",
) -> np.ndarray:
    """One global daily series (e.g. oil) reindexed to ``start..end`` and forward-filled."""

    data = df[[date_col, value_col]].copy()
    data[date_col] = pd.to_datetime(data[date_col])
    data = data.drop_duplicates(date_col).set_index(date_col)[value_col].astype("float64")
    first = min(data.index.min(), start) if len(data) else start
    calendar = pd.date_range(first, max(end, start), freq="D")
    filled = data.reindex(calendar).ffill()
    return filled.loc[start:end].to_numpy()
