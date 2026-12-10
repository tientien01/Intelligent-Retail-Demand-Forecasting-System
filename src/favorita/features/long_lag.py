"""Design A: long lags (SPEC R1 A).

Every sales, transactions and oil feature of a row dated ``d`` reads only
data dated on or before ``d - min_lag``. With ``min_lag = 16`` and a 15-day
horizon, no feature of a validation row can see the forecast window, so the
table is built once on the full panel and is cutoff-safe by construction.
Calendar, holidays, store metadata and ``onpromotion`` of the row's own date
are known in advance and are allowed.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .calendar import add_calendar_features
from .external import add_holiday_features, add_store_features
from .grid import build_daily_matrix, daily_series, day_offsets, history_matrices, shift_rows

SERIES_KEYS = ["store_nbr", "family"]
SORT_COLS = ["date", "store_nbr", "family"]


def _lookup(matrix: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    valid = (rows >= 0) & (rows < matrix.shape[0]) & (cols >= 0)
    out = np.full(len(rows), np.nan, dtype="float32")
    out[valid] = matrix[rows[valid], cols[valid]]
    return out


def long_lag_history(
    history_df: pd.DataFrame,
    rows_df: pd.DataFrame,
    *,
    min_lag: int = 16,
    lags: Iterable[int] = (16, 21, 28, 35, 42, 364),
    windows: Iterable[int] = (7, 14, 28, 56),
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """History features (float32) for each row of ``rows_df``, read from ``history_df``."""

    lags = sorted({int(k) for k in lags})
    if min(lags) < min_lag:
        raise ValueError(f"every lag must be >= min_lag={min_lag}: {lags}")

    end = max(pd.Timestamp(history_df["date"].max()), pd.Timestamp(rows_df["date"].max()))
    sales = build_daily_matrix(history_df, SERIES_KEYS, "sales", end=end)
    day = day_offsets(rows_df["date"], sales.start)
    col = sales.series_index(rows_df)

    features: dict[str, np.ndarray] = {}
    for k in lags:
        features[f"sales_lag_{k}"] = _lookup(shift_rows(sales.values, k), day, col)

    # Windows end at d - min_lag: as-of stats of day t, read at row t + min_lag.
    stats = history_matrices(sales.values, windows)
    lag_day = day - min_lag
    for name, matrix in stats.items():
        if name == "dow_mean_4w":
            continue
        features[f"sales_{name}_lag{min_lag}"] = _lookup(matrix, lag_day, col)
    # Same weekday as the target: mean of lags 21, 28, 35, 42 (all >= min_lag).
    dow_lag = 7 * int(np.ceil(min_lag / 7))
    features[f"sales_dow_mean_4w_lag{dow_lag}"] = _lookup(stats["dow_mean_4w"], day - dow_lag, col)

    if transactions_df is not None and "transactions" in transactions_df.columns:
        trans = transactions_df.groupby(["date", "store_nbr"], as_index=False)["transactions"].sum()
        trans["date"] = pd.to_datetime(trans["date"])
        tmat = build_daily_matrix(trans, ["store_nbr"], "transactions", start=sales.start, end=end)
        store_col = tmat.series_index(rows_df)
        for k in sorted({min_lag, 21, 28}):
            features[f"transactions_lag_{k}"] = _lookup(shift_rows(tmat.values, k), day, store_col)
        frame = pd.DataFrame(tmat.values)
        for window in (7, 28):
            rolled = frame.rolling(window, min_periods=1).mean().to_numpy()
            features[f"transactions_roll_mean_{window}_lag{min_lag}"] = _lookup(rolled, lag_day, store_col)

    if oil_df is not None and "dcoilwtico" in oil_df.columns:
        price = daily_series(oil_df, "dcoilwtico", sales.start, end)[:, None]
        zeros = np.zeros(len(day), dtype=int)
        features[f"oil_lag_{min_lag}"] = _lookup(price, lag_day, zeros)
        price_frame = pd.DataFrame(price)
        for window in (7, 28):
            rolled = price_frame.rolling(window, min_periods=1).mean().to_numpy()
            features[f"oil_roll_mean_{window}_lag{min_lag}"] = _lookup(rolled, lag_day, zeros)

    return pd.DataFrame(features, index=rows_df.index)


def add_known_in_advance(
    df: pd.DataFrame,
    stores_df: pd.DataFrame | None,
    holidays_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Calendar, store metadata and holidays of each row's own date."""

    data = add_calendar_features(df)
    data = add_store_features(data, stores_df)
    return add_holiday_features(data, holidays_df)


def build_long_lag_features(
    df: pd.DataFrame,
    *,
    min_lag: int = 16,
    lags: Iterable[int] = (16, 21, 28, 35, 42, 364),
    windows: Iterable[int] = (7, 14, 28, 56),
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
    rows: pd.Series | None = None,
) -> pd.DataFrame:
    """Design A feature table: one row per input row, sorted by date, store, family.

    ``rows`` (optional boolean mask over ``df``) limits the output rows; the
    history is always read from the whole of ``df``.
    """

    history = df.copy()
    history["date"] = pd.to_datetime(history["date"])
    out = history if rows is None else history.loc[np.asarray(rows, dtype=bool)]
    out = out.sort_values(SORT_COLS).reset_index(drop=True)

    hist = long_lag_history(
        history,
        out,
        min_lag=min_lag,
        lags=lags,
        windows=windows,
        oil_df=oil_df,
        transactions_df=transactions_df,
    )
    out = pd.concat([out, hist], axis=1)
    out = add_known_in_advance(out, stores_df, holidays_df)
    return out.sort_values(SORT_COLS).reset_index(drop=True)
