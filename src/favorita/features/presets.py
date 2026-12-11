"""Model-family feature presets built from shared feature primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd

import dataclasses

from .calendar import add_calendar_features, add_pay_cycle_features
from .cleaning import cap_known_outliers
from .external import add_holiday_features, add_oil_features, add_store_features, add_transaction_features
from .history import (
    add_promotion_history_features,
    add_sales_history_features,
    prepare_panel,
    restore_panel_order,
)
from ..config import HORIZON
from .direct import _build_direct, training_cutoffs
from .grid import mask_after
from .long_lag import build_long_lag_features
from .options import FeatureOptions
from .training_filter import training_row_mask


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


DESIGNS = ("long_lag", "direct")
# Data that is unknown after the cutoff; masked before any feature is built.
_MASK = {"sales": ["sales"], "transactions": ["transactions"], "oil": ["dcoilwtico"]}


def _masked_inputs(df, train_end, oil_df, transactions_df):
    sales = mask_after(df, train_end, _MASK["sales"])
    trans = None if transactions_df is None else mask_after(transactions_df, train_end, _MASK["transactions"])
    oil = None if oil_df is None else mask_after(oil_df, train_end, _MASK["oil"])
    return sales, oil, trans


def _restore_actual_sales(features: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Put the true target back after features were built from masked sales."""

    actual = df[["date", "store_nbr", "family", "sales"]].copy()
    actual["date"] = pd.to_datetime(actual["date"])
    out = features.drop(columns="sales").merge(
        actual, on=["date", "store_nbr", "family"], how="left", validate="many_to_one"
    )
    return out[features.columns]


def _check_design(design: str) -> None:
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, got {design!r}")


def _resolve_options(options: FeatureOptions | None, design: str, encodings: bool = False) -> FeatureOptions:
    """Validated options; the legacy ``encodings=True`` keyword switches G6 on."""

    options = FeatureOptions() if options is None else options
    if encodings and not options.encodings:
        options = dataclasses.replace(options, encodings=True)
    options.validate()
    direct_only = [
        name
        for name, on in (
            ("encodings", options.encodings),
            ("rel_promo", options.rel_promo),
            ("quake", options.quake),
            ("train_filters", bool(options.train_filters)),
        )
        if on
    ]
    if direct_only and design != "direct":
        raise ValueError(f"options {direct_only} need design='direct', got {design!r}")
    return options


def _direct_kwargs(options: FeatureOptions) -> dict:
    return dict(encodings=options.encodings, rel_promo=options.rel_promo, quake=options.quake)


def build_fold_features(
    df: pd.DataFrame,
    train_end: pd.Timestamp,
    *,
    design: str = "direct",
    horizon: int = HORIZON,
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
    options: FeatureOptions | None = None,
) -> pd.DataFrame:
    """Build features for one validation fold whose training data ends at ``train_end``.

    Contract (SPEC R1): features of rows dated after ``train_end`` depend only
    on sales, transactions and oil dated on or before ``train_end``. Calendar,
    holidays, store metadata and ``onpromotion`` are known in advance. Sales,
    transactions and oil after ``train_end`` are masked before anything is
    built; ``sales`` holds the true target again in the returned table.

    ``design="direct"`` returns the as-of frame for cutoff ``train_end``
    (series x h = 1..horizon); ``design="long_lag"`` returns every row of
    ``df`` up to ``train_end + horizon`` with long-lag features.

    ``options`` (``FeatureOptions``) adds the R10 feature switches; None or
    the defaults give the R3 features. Training filters do not apply here
    (there is no training frame).
    """

    _check_design(design)
    options = _resolve_options(options, design)
    train_end = pd.Timestamp(train_end)
    if options.clean_outliers:
        df = cap_known_outliers(df, train_end)
    sales, oil, trans = _masked_inputs(df, train_end, oil_df, transactions_df)
    kwargs = dict(stores_df=stores_df, holidays_df=holidays_df, oil_df=oil, transactions_df=trans)
    if design == "direct":
        features = _build_direct(sales, df, [train_end], horizon=horizon, **_direct_kwargs(options), **kwargs)
    else:
        rows = pd.to_datetime(sales["date"]) <= train_end + pd.Timedelta(days=horizon)
        features = _restore_actual_sales(build_long_lag_features(sales, rows=rows, **kwargs), df)
    if options.pay_cycle:
        features = add_pay_cycle_features(features)
    return features


def build_fold_dataset(
    df: pd.DataFrame,
    fold,
    *,
    design: str,
    n_cutoffs: int = 52,
    step_days: int = 7,
    horizon: int = HORIZON,
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
    encodings: bool = False,
    options: FeatureOptions | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Train and validation tables for one fold of ``build_validation_folds``.

    Both designs train on the same target-date span: ``(first_cutoff,
    train_end]`` with ``first_cutoff = training_cutoffs(...)[0]``. Design B
    builds one as-of frame per training cutoff; design A uses every row in
    that span. Validation rows are the fold window ``[valid_start,
    valid_end]``; for design B they are the as-of frame for ``train_end``.

    ``encodings=True`` adds the G6 columns (R4: last-year sales, family and
    store means as of each cutoff); only ``design="direct"`` supports it.

    ``options`` (``FeatureOptions``, R10) switches the extra features and the
    training-row filters; None or ``FeatureOptions()`` give exactly the R3
    frames. ``clean_outliers`` caps known outliers dated <= ``train_end``
    before anything is built; ``train_filters`` drop rows of the training
    frame only (never of the validation frame) and read sales up to
    ``train_end`` only. ``encodings``, ``rel_promo``, ``quake`` and
    ``train_filters`` need ``design="direct"``.
    """

    _check_design(design)
    options = _resolve_options(options, design, encodings)
    train_end = pd.Timestamp(fold["train_end"])
    valid_start, valid_end = pd.Timestamp(fold["valid_start"]), pd.Timestamp(fold["valid_end"])
    cutoffs = training_cutoffs(train_end, n_cutoffs=n_cutoffs, step_days=step_days, horizon=horizon)
    if options.clean_outliers:
        df = cap_known_outliers(df, train_end)
    sales, oil, trans = _masked_inputs(df, train_end, oil_df, transactions_df)
    kwargs = dict(stores_df=stores_df, holidays_df=holidays_df, oil_df=oil, transactions_df=trans)

    if design == "direct":
        frame = _build_direct(
            sales, df, [*cutoffs, train_end], horizon=horizon, **_direct_kwargs(options), **kwargs
        )
        is_train = frame["cutoff"] < train_end
    else:
        dates = pd.to_datetime(sales["date"])
        rows = (dates > cutoffs[0]) & (dates <= valid_end)
        frame = _restore_actual_sales(build_long_lag_features(sales, rows=rows, **kwargs), df)
        is_train = frame["date"] <= train_end

    in_window = frame["date"].between(valid_start, valid_end)
    train_df = frame.loc[is_train & (frame["date"] <= train_end) & frame["sales"].notna()]
    valid_df = frame.loc[~is_train & in_window & frame["sales"].notna()]
    del frame
    if options.train_filters:
        keep = training_row_mask(train_df, sales, options.train_filters, options.dead_window)
        train_df = train_df.loc[keep]
    del sales
    if options.pay_cycle:
        train_df = add_pay_cycle_features(train_df)
        valid_df = add_pay_cycle_features(valid_df)

    families = sorted(pd.Series(df["family"]).dropna().astype(str).unique())
    stores = sorted(pd.Series(df["store_nbr"]).dropna().unique())
    store_categories = _store_categories(stores_df)
    train_df = _as_model_table(train_df, families, stores, store_categories)
    valid_df = _as_model_table(valid_df, families, stores, store_categories)
    categorical = _categorical_columns(train_df)
    excluded = {"cutoff"}
    feature_columns = [
        c for c in dict.fromkeys(categorical + _numeric_columns(train_df, categorical)) if c not in excluded
    ]
    return train_df, valid_df, feature_columns


STORE_CATEGORY_COLUMNS = ("city", "state", "type", "cluster")


def _store_categories(stores_df: pd.DataFrame | None) -> dict[str, list]:
    """Category sets of the store metadata columns, from the full store table.

    Taken from ``stores_df`` rather than from the fold frame, so a store that
    is absent from a fold (or from only its train or valid rows) cannot change
    the encoding.
    """

    if stores_df is None:
        return {}
    return {
        column: sorted(pd.Series(stores_df[column]).dropna().unique().tolist())
        for column in STORE_CATEGORY_COLUMNS
        if column in stores_df.columns
    }


def _as_model_table(
    frame: pd.DataFrame,
    families: list[str],
    stores: list,
    store_categories: dict[str, list] | None = None,
) -> pd.DataFrame:
    """Float32 features and fixed category sets, so train and valid encode alike."""

    out = frame.reset_index(drop=True)
    floats = out.select_dtypes(include=["float64"]).columns.drop("sales", errors="ignore")
    out[floats] = out[floats].astype("float32")
    out["family"] = pd.Categorical(out["family"].astype(str), categories=families)
    out["store_nbr"] = pd.Categorical(out["store_nbr"], categories=stores)
    store_categories = store_categories or {}
    for column in STORE_CATEGORY_COLUMNS:
        if column not in out.columns:
            continue
        if column in store_categories:
            out[column] = pd.Categorical(out[column], categories=store_categories[column])
        else:
            out[column] = out[column].astype("category")
    return out


def _categorical_columns(data: pd.DataFrame) -> list[str]:
    return [
        column
        for column in ["store_nbr", "family", "city", "state", "type", "cluster"]
        if column in data.columns
    ]


def _numeric_columns(data: pd.DataFrame, categorical_columns: list[str]) -> list[str]:
    excluded = set(categorical_columns) | {"date", "sales", "id", "cutoff", "__is_train"}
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
