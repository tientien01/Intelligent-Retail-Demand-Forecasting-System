"""Leakage regression tests for fold feature building (SPEC.md, R2).

A forecast for the 15 days after ``train_end`` cannot know sales or
transactions from inside that window. So if every such value is changed,
the features of the validation rows must stay exactly the same.
"""

import numpy as np
import pandas as pd
import pytest

from favorita.features import build_fold_features
from favorita.validation.contracts import build_validation_folds

HORIZON_DAYS = 15
SORT_COLS = ["date", "store_nbr", "family"]


@pytest.fixture
def panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small deterministic panel: 2 stores x 2 families x 60 days."""

    rng = np.random.default_rng(42)
    dates = pd.date_range("2017-01-01", periods=60, freq="D")
    index = pd.MultiIndex.from_product(
        [dates, [1, 2], ["GROCERY I", "PRODUCE"]],
        names=["date", "store_nbr", "family"],
    )
    sales_df = index.to_frame(index=False)
    weekly = 1.0 + 0.3 * np.sin(2 * np.pi * sales_df["date"].dt.dayofweek / 7)
    sales_df["sales"] = np.round(100 * weekly + rng.normal(0, 10, len(sales_df)), 2).clip(lower=0)
    sales_df.loc[rng.random(len(sales_df)) < 0.1, "sales"] = 0.0
    sales_df["onpromotion"] = rng.integers(0, 5, len(sales_df))

    transactions_df = pd.MultiIndex.from_product(
        [dates, [1, 2]], names=["date", "store_nbr"]
    ).to_frame(index=False)
    transactions_df["transactions"] = rng.integers(500, 1500, len(transactions_df)).astype(float)
    return sales_df, transactions_df


def _fold_boundaries(sales_df: pd.DataFrame) -> pd.Series:
    folds = build_validation_folds(sales_df, n_folds=1, horizon_days=HORIZON_DAYS)
    return folds.iloc[0]


def _validation_features(
    sales_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    fold: pd.Series,
) -> pd.DataFrame:
    features = build_fold_features(
        sales_df,
        fold["train_end"],
        transactions_df=transactions_df,
    )
    is_valid = features["date"].between(fold["valid_start"], fold["valid_end"])
    valid = features.loc[is_valid].sort_values(SORT_COLS).reset_index(drop=True)
    return valid.drop(columns="sales")


def _changed_columns(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    changed = []
    for column in before.columns:
        left, right = before[column], after[column]
        if pd.api.types.is_numeric_dtype(left):
            same = np.isclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                rtol=1e-9,
                atol=0.0,
                equal_nan=True,
            )
        else:
            same = (left == right) | (left.isna() & right.isna())
        if not bool(np.all(same)):
            changed.append(column)
    return changed


@pytest.mark.xfail(
    strict=True,
    reason="Known leakage: history features read the forecast window (fixed by R1).",
)
def test_validation_features_ignore_data_after_cutoff(panel):
    sales_df, transactions_df = panel
    fold = _fold_boundaries(sales_df)
    before = _validation_features(sales_df, transactions_df, fold)

    perturbed_sales = sales_df.copy()
    after_cutoff = perturbed_sales["date"] > fold["train_end"]
    perturbed_sales.loc[after_cutoff, "sales"] = perturbed_sales.loc[after_cutoff, "sales"] * 10 + 7

    perturbed_transactions = transactions_df.copy()
    after_cutoff = perturbed_transactions["date"] > fold["train_end"]
    perturbed_transactions.loc[after_cutoff, "transactions"] = (
        perturbed_transactions.loc[after_cutoff, "transactions"] * 10 + 7
    )

    after = _validation_features(perturbed_sales, perturbed_transactions, fold)

    assert list(after.columns) == list(before.columns)
    changed = _changed_columns(before, after)
    assert not changed, (
        f"Validation features use data after train_end={fold['train_end'].date()}: {changed}"
    )


def test_features_react_to_history_before_cutoff(panel):
    """Guard: the leakage test is meaningful only if history features see past data."""

    sales_df, transactions_df = panel
    fold = _fold_boundaries(sales_df)
    before = _validation_features(sales_df, transactions_df, fold)

    perturbed_sales = sales_df.copy()
    on_cutoff = perturbed_sales["date"] == fold["train_end"]
    perturbed_sales.loc[on_cutoff, "sales"] = perturbed_sales.loc[on_cutoff, "sales"] * 10 + 7

    after = _validation_features(perturbed_sales, transactions_df, fold)

    history_columns = [column for column in before.columns if column.startswith("sales_")]
    assert history_columns, "no sales history features were built"
    assert _changed_columns(before[history_columns], after[history_columns]), (
        "sales history features ignore data on train_end"
    )
