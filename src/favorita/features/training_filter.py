"""Training-row filters (R10): drop rows that teach the model the wrong thing.

Applied to the training frame only; validation rows are never filtered.
Every filter reads masked sales (NaN after ``train_end``) at or before the
row's cutoff or target date, both of which are on or before ``train_end``.

- ``leading_zeros``: the series has no sale > 0 on or before the row's
  cutoff (it has not started selling yet);
- ``closures``: the row's store sells 0 in total on the target date while at
  least one other store sells that day (store closed);
- ``dead_series``: the series sold 0 on every day of the ``dead_window`` days
  up to the cutoff (missing days count as 0).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .options import TRAIN_FILTERS

SERIES_KEYS = ["store_nbr", "family"]


def _check_filters(filters: Iterable[str]) -> tuple[str, ...]:
    filters = tuple(filters)
    unknown = [name for name in filters if name not in TRAIN_FILTERS]
    if unknown:
        raise ValueError(f"unknown training filters {unknown}; choose from {TRAIN_FILTERS}")
    return filters


def _keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [frame["store_nbr"].astype(str).to_numpy(), frame["family"].astype(str).to_numpy()], names=SERIES_KEYS
    )


def _sold_matrix(masked_sales: pd.DataFrame):
    """(day x series) matrix of ``sales > 0`` (missing or NaN = False), its start date and series index."""

    sales = masked_sales[["date", "store_nbr", "family", "sales"]].copy()
    sales["date"] = pd.to_datetime(sales["date"]).dt.normalize()
    start, end = sales["date"].min(), sales["date"].max()
    n_days = int((end - start).days) + 1
    series = _keys(sales).unique()
    cols = series.get_indexer(_keys(sales))
    rows = (sales["date"] - start).dt.days.to_numpy()
    sold = np.zeros((n_days, len(series)), dtype=bool)
    sold[rows, cols] = sales["sales"].to_numpy(dtype=float) > 0  # NaN > 0 is False
    return sold, start, series


def training_row_mask(
    train_df: pd.DataFrame,
    masked_sales: pd.DataFrame,
    filters: Iterable[str],
    dead_window: int = 28,
) -> np.ndarray:
    """Boolean array over ``train_df`` rows: True = keep.

    ``train_df`` needs ``date``, ``store_nbr``, ``family`` and ``cutoff``;
    ``masked_sales`` holds sales with every value after ``train_end`` masked.
    Filters combine as the union of their drops; no filters keep every row.
    """

    filters = _check_filters(filters)
    keep = np.ones(len(train_df), dtype=bool)
    if not filters or len(train_df) == 0:
        return keep
    if int(dead_window) < 1:
        raise ValueError(f"dead_window must be >= 1, got {dead_window}")

    sold, start, series = _sold_matrix(masked_sales)
    n_days = sold.shape[0]
    col = series.get_indexer(_keys(train_df))
    known = col >= 0

    if "leading_zeros" in filters or "dead_series" in filters:
        cutoff_day = (pd.to_datetime(train_df["cutoff"]).dt.normalize() - start).dt.days.to_numpy()
        in_grid = known & (cutoff_day >= 0)
        day = np.clip(cutoff_day, 0, n_days - 1)
        safe_col = np.where(known, col, 0)

        if "leading_zeros" in filters:
            started = np.maximum.accumulate(sold, axis=0)
            has_sold = np.where(in_grid, started[day, safe_col], False)
            keep &= has_sold | ~known

        if "dead_series" in filters:
            window = int(dead_window)
            counts = np.cumsum(sold, axis=0, dtype=np.int64)
            upto = np.where(in_grid, counts[day, safe_col], 0)
            before_day = day - window
            before = np.where(in_grid & (before_day >= 0), counts[np.maximum(before_day, 0), safe_col], 0)
            alive = (upto - before) > 0
            keep &= alive | ~known

    if "closures" in filters:
        sales = masked_sales[["date", "store_nbr", "sales"]].copy()
        sales["date"] = pd.to_datetime(sales["date"]).dt.normalize()
        sales["store_nbr"] = sales["store_nbr"].astype(str)
        totals = sales.groupby(["date", "store_nbr"])["sales"].sum(min_count=1)
        open_stores = (totals > 0).groupby(level="date").sum()
        closed = totals.loc[totals == 0]
        # A store is closed when it sells 0 while some other store sells that day.
        closed = closed.loc[open_stores.reindex(closed.index.get_level_values("date")).to_numpy() > 0]
        closed_keys = pd.MultiIndex.from_arrays(
            [closed.index.get_level_values("date"), closed.index.get_level_values("store_nbr")]
        )
        row_keys = pd.MultiIndex.from_arrays(
            [pd.to_datetime(train_df["date"]).dt.normalize().to_numpy(), train_df["store_nbr"].astype(str).to_numpy()]
        )
        keep &= ~row_keys.isin(closed_keys)

    return keep
