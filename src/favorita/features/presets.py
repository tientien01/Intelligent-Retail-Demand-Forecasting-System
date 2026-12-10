"""Model-family feature presets built from shared feature primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import add_calendar_features
from .external import add_holiday_features, add_oil_features, add_store_features, add_transaction_features
from .history import (
    add_promotion_history_features,
    add_sales_history_features,
    prepare_panel,
    restore_panel_order,
)


def build_common_features(
    df: pd.DataFrame,
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build features shared by all model families."""

    data = add_calendar_features(df)
    data = add_store_features(data, stores_df)
    data = add_holiday_features(data, holidays_df)
    data = add_oil_features(data, oil_df)
    data = add_transaction_features(data, transactions_df)

    # Both history builders use the same panel order. Sorting and restoring
    # once avoids two full-table sorts for every feature preset.
    data = prepare_panel(data, ["store_nbr", "family"], "date")
    data = add_sales_history_features(
        data,
        assume_sorted=True,
        restore_order=False,
        copy_data=False,
    )
    data = add_promotion_history_features(
        data,
        assume_sorted=True,
        restore_order=False,
        copy_data=False,
    )
    return restore_panel_order(data)


def build_fold_features(
    df: pd.DataFrame,
    train_end: pd.Timestamp,
    *,
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build features for one validation fold whose training data ends at ``train_end``.

    Contract: features of rows dated after ``train_end`` may depend only on
    sales and transactions dated on or before ``train_end``. Calendar,
    holidays, store metadata and ``onpromotion`` are known in advance.

    Known defect (SPEC.md, R1): this still builds every feature on the full
    panel and ignores ``train_end``, so history features of validation rows
    read sales and transactions from inside the forecast window.
    ``tests/test_leakage.py`` checks the contract.
    """

    return build_common_features(
        df=df,
        stores_df=stores_df,
        holidays_df=holidays_df,
        oil_df=oil_df,
        transactions_df=transactions_df,
    )


def _categorical_columns(data: pd.DataFrame) -> list[str]:
    return [
        column
        for column in ["store_nbr", "family", "city", "state", "type", "cluster"]
        if column in data.columns
    ]


def _numeric_columns(data: pd.DataFrame, categorical_columns: list[str]) -> list[str]:
    excluded = set(categorical_columns) | {"date", "sales", "id", "__is_train"}
    return [column for column in data.columns if column not in excluded and pd.api.types.is_numeric_dtype(data[column])]


def build_linear_features(**kwargs: object) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build a linear-friendly table and return data, feature columns, categories."""

    data = build_common_features(**kwargs)
    lag_like = [
        column for column in data.columns
        if column.startswith("sales_lag_") or column.startswith("sales_roll_")
    ]
    for column in lag_like:
        if pd.api.types.is_numeric_dtype(data[column]):
            data[f"log1p_{column}"] = np.log1p(data[column].clip(lower=0))

    if {"family", "onpromotion"}.issubset(data.columns):
        data["family_onpromotion"] = data["family"].astype("string") + "__" + data["onpromotion"].astype("string")
    data["dayofweek_onpromotion"] = data["dayofweek"] * data["onpromotion"]

    categorical = _categorical_columns(data) + (["family_onpromotion"] if "family_onpromotion" in data else [])
    for column in categorical:
        data[column] = data[column].astype("string")
    numeric = _numeric_columns(data, categorical)
    feature_columns = list(dict.fromkeys(categorical + numeric))
    return data, feature_columns, categorical


def build_tree_features(**kwargs: object) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build a tree-friendly table using native categorical columns."""

    data = build_common_features(**kwargs)
    categorical = _categorical_columns(data)
    for column in categorical:
        data[column] = data[column].astype("category")
    feature_columns = list(dict.fromkeys(categorical + _numeric_columns(data, categorical)))
    return data, feature_columns, categorical


def build_deep_learning_features(**kwargs: object) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build tabular inputs for a later sequence-window adapter."""

    data = build_common_features(**kwargs)
    categorical = _categorical_columns(data)
    feature_columns = list(dict.fromkeys(categorical + _numeric_columns(data, categorical)))
    return data, feature_columns, categorical
