"""Leakage regression tests for fold feature building (SPEC.md R1, R2).

A forecast for the HORIZON (16) days after ``train_end`` cannot know sales,
transactions or oil prices from inside that window. So if every such value
is changed, the features of the validation rows must stay exactly the same,
for both feature designs.
"""

import pandas as pd
import pytest
from conftest import SORT_COLS, align, changed_columns, perturb_after

from favorita.features import build_fold_features
from favorita.validation.folds import build_validation_folds

from favorita.config import HORIZON as HORIZON_DAYS
DESIGNS = ["long_lag", "direct"]


def _fold(sales_df: pd.DataFrame) -> pd.Series:
    folds = build_validation_folds(sales_df, n_folds=1, horizon_days=HORIZON_DAYS)
    return folds.iloc[0]


def _validation_features(sales_df, transactions_df, oil_df, train_end, design):
    features = build_fold_features(
        sales_df,
        train_end,
        design=design,
        transactions_df=transactions_df,
        oil_df=oil_df,
    )
    window_end = train_end + pd.Timedelta(days=HORIZON_DAYS)
    in_window = (features["date"] > train_end) & (features["date"] <= window_end)
    return features.loc[in_window].drop(columns="sales")


# SPEC R2 / R1: features of validation rows ignore sales, transactions and oil after train_end
@pytest.mark.parametrize("design", DESIGNS)
def test_validation_features_ignore_data_after_cutoff(data, design):
    train_end = _fold(data.sales)["train_end"]
    before = _validation_features(
        data.sales, data.transactions, data.oil, train_end, design
    )
    assert len(before) > 0, "no validation rows were built"

    after = _validation_features(
        perturb_after(data.sales, train_end, "sales"),
        perturb_after(data.transactions, train_end, "transactions"),
        perturb_after(data.oil, train_end, "dcoilwtico"),
        train_end,
        design,
    )

    left, right = align(before, after, SORT_COLS)
    changed = changed_columns(left, right)
    assert not changed, (
        f"[{design}] validation features use data after train_end={train_end.date()}: {changed}"
    )


# SPEC R2 guard: the leakage test is meaningful only if history features see past data.
# Perturbs [train_end - 20, train_end], so it also holds for design A (min lag 16).
@pytest.mark.parametrize("design", DESIGNS)
def test_features_react_to_history_before_cutoff(data, design):
    train_end = _fold(data.sales)["train_end"]
    before = _validation_features(
        data.sales, data.transactions, data.oil, train_end, design
    )

    perturbed = data.sales.copy()
    recent = perturbed["date"].between(train_end - pd.Timedelta(days=20), train_end)
    perturbed.loc[recent, "sales"] = perturbed.loc[recent, "sales"] * 10 + 7

    after = _validation_features(
        perturbed, data.transactions, data.oil, train_end, design
    )

    left, right = align(before, after, SORT_COLS)
    assert changed_columns(left, right), (
        f"[{design}] no validation feature reacts to sales in [train_end - 20, train_end]"
    )
