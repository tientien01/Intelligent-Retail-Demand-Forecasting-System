"""Leakage-safe lag, rolling, and promotion-history features."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def prepare_panel(
    df: pd.DataFrame,
    group_cols: list[str],
    date_col: str,
) -> pd.DataFrame:
    """Sort a panel once and preserve its original row order for later restore."""

    data = df.copy()
    data["__feature_row_order"] = np.arange(len(data), dtype="int64")
    return data.sort_values(group_cols + [date_col]).reset_index(drop=True)


def restore_panel_order(data: pd.DataFrame) -> pd.DataFrame:
    """Restore the input order after panel-based feature calculations."""

    return (
        data.sort_values("__feature_row_order")
        .drop(columns="__feature_row_order")
        .reset_index(drop=True)
    )


def _grouped_rolling_stats(
    data: pd.DataFrame,
    value_col: str,
    group_cols: list[str],
    window: int,
) -> pd.DataFrame:
    """Calculate several rolling statistics in one grouped rolling operation."""

    stats = (
        data.groupby(group_cols, sort=False, observed=True)[value_col]
        .rolling(window, min_periods=1)
        .agg(["mean", "std", "min", "max"])
    )
    # groupby.rolling returns a MultiIndex ordered by group. Drop the group
    # levels and restore the sorted panel row order before assigning columns.
    return stats.droplevel(group_cols).sort_index()


def _grouped_rolling_mean(
    data: pd.DataFrame,
    value_col: str,
    group_cols: list[str],
    window: int,
) -> pd.Series:
    """Calculate one grouped rolling mean and align it to the panel rows."""

    values = (
        data.groupby(group_cols, sort=False, observed=True)[value_col]
        .rolling(window, min_periods=1)
        .mean()
    )
    return values.droplevel(group_cols).sort_index()


def add_sales_history_features(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
    lags: Iterable[int] = (1, 7, 14, 28),
    windows: Iterable[int] = (7, 14, 28),
    target_col: str = "sales",
    date_col: str = "date",
    assume_sorted: bool = False,
    restore_order: bool = True,
    copy_data: bool = True,
) -> pd.DataFrame:
    """Add target-history features using only observations before each row.

    Missing values are intentionally preserved. The model-specific preprocessing
    layer decides whether to impute them or let the estimator handle them.
    """

    group_cols = group_cols or ["store_nbr", "family"]
    missing = [c for c in [*group_cols, date_col, target_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing history columns: {missing}")

    data = (
        df.copy()
        if assume_sorted and copy_data
        else (df if assume_sorted else prepare_panel(df, group_cols, date_col))
    )
    grouped = data.groupby(group_cols, sort=False, observed=True)[target_col]

    for lag in lags:
        name = f"sales_lag_{int(lag)}"
        data[name] = grouped.shift(int(lag))
        data[f"{name}_missing"] = data[name].isna().astype("int8")

    data["__sales_lag_1"] = grouped.shift(1)
    data["__sales_is_zero_lag_1"] = data["__sales_lag_1"].eq(0).astype("float32")

    for window in windows:
        stats = _grouped_rolling_stats(
            data=data,
            value_col="__sales_lag_1",
            group_cols=group_cols,
            window=int(window),
        )
        data[f"sales_roll_mean_{window}"] = stats["mean"].to_numpy()
        data[f"sales_roll_std_{window}"] = stats["std"].to_numpy()
        data[f"sales_roll_min_{window}"] = stats["min"].to_numpy()
        data[f"sales_roll_max_{window}"] = stats["max"].to_numpy()
        data[f"sales_roll_zero_rate_{window}"] = _grouped_rolling_mean(
            data=data,
            value_col="__sales_is_zero_lag_1",
            group_cols=group_cols,
            window=int(window),
        ).to_numpy()
        data[f"sales_roll_mean_{window}_missing"] = (
            data[f"sales_roll_mean_{window}"].isna().astype("int8")
        )

    if {"sales_roll_mean_7", "sales_roll_mean_28"}.issubset(data.columns):
        data["sales_trend_7_28"] = (
            data["sales_roll_mean_7"] / data["sales_roll_mean_28"].clip(lower=1e-6)
        )
    data = data.drop(columns=["__sales_lag_1", "__sales_is_zero_lag_1"])
    return restore_panel_order(data) if restore_order else data


def add_promotion_history_features(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
    lags: Iterable[int] = (1, 7),
    windows: Iterable[int] = (7, 14),
    date_col: str = "date",
    assume_sorted: bool = False,
    restore_order: bool = True,
    copy_data: bool = True,
) -> pd.DataFrame:
    """Add promotion history without using the current row's promotion."""

    group_cols = group_cols or ["store_nbr", "family"]
    data = (
        df.copy()
        if assume_sorted and copy_data
        else (df if assume_sorted else prepare_panel(df, group_cols, date_col))
    )
    grouped = data.groupby(group_cols, sort=False, observed=True)["onpromotion"]

    for lag in lags:
        data[f"onpromotion_lag_{lag}"] = grouped.shift(int(lag))
    data["__onpromotion_lag_1"] = grouped.shift(1)
    for window in windows:
        data[f"onpromotion_roll_mean_{window}"] = _grouped_rolling_mean(
            data=data,
            value_col="__onpromotion_lag_1",
            group_cols=group_cols,
            window=int(window),
        ).to_numpy()

    data = data.drop(columns="__onpromotion_lag_1")
    return restore_panel_order(data) if restore_order else data
