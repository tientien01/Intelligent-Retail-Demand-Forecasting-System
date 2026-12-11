"""Design A (long lags) and design B (cutoff-anchored direct) feature builders (SPEC R1).

New modules are imported inside each test, so a missing module fails each
test on its own instead of hiding the whole file behind a collection error.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import SORT_COLS, align, changed_columns, mask_after_nan, perturb_after

from favorita.validation.folds import build_validation_folds

from favorita.config import HORIZON
SERIES = ["store_nbr", "family"]


# ---------------------------------------------------------------- design A


# SPEC R1 A + R8 calendar lags: sales_lag_16 is the sales 16 calendar days earlier, NaN if absent
def test_long_lag_sales_lag_16_counts_calendar_days(data):
    from favorita.features.long_lag import build_long_lag_features

    sales = data.sales.copy()
    gap = pd.Timestamp("2017-02-10")
    gap_series = (sales["store_nbr"] == 1) & (sales["family"] == "GROCERY I")
    sales = sales.loc[~(gap_series & (sales["date"] == gap))].reset_index(drop=True)

    out = build_long_lag_features(sales)

    assert "sales_lag_16" in out.columns
    assert len(out) == len(sales)
    lookup = sales.set_index(["date", *SERIES])["sales"]
    for _, row in out.iterrows():
        source = (row["date"] - pd.Timedelta(days=16), row["store_nbr"], row["family"])
        expected = lookup.get(source, np.nan)
        actual = row["sales_lag_16"]
        if np.isnan(expected):
            assert np.isnan(actual), f"sales_lag_16 should be NaN at {row['date'].date()}"
        else:
            assert actual == pytest.approx(expected), (
                f"sales_lag_16 at {row['date'].date()} {source[1:]} should equal sales on "
                f"{source[0].date()}"
            )

    hole = out.loc[
        (out["date"] == gap + pd.Timedelta(days=16))
        & (out["store_nbr"] == 1)
        & (out["family"] == "GROCERY I"),
        "sales_lag_16",
    ]
    assert len(hole) == 1 and np.isnan(hole.iloc[0])


# SPEC R1 A ("provably cutoff-safe"): features of rows up to train_end + HORIZON are identical
# when sales, transactions and oil after train_end are NaN-masked or perturbed
@pytest.mark.parametrize("change", ["mask", "perturb"])
def test_long_lag_features_equal_on_masked_and_unmasked_panels(data, change):
    from favorita.features.long_lag import build_long_lag_features

    train_end = data.sales["date"].max() - pd.Timedelta(days=30)
    edit = mask_after_nan if change == "mask" else perturb_after

    def build(sales, transactions, oil):
        out = build_long_lag_features(
            sales,
            stores_df=data.stores,
            holidays_df=data.holidays,
            oil_df=oil,
            transactions_df=transactions,
        )
        keep = out["date"] <= train_end + pd.Timedelta(days=HORIZON)
        return out.loc[keep].drop(columns="sales")

    before = build(data.sales, data.transactions, data.oil)
    after = build(
        edit(data.sales, train_end, "sales"),
        edit(data.transactions, train_end, "transactions"),
        edit(data.oil, train_end, "dcoilwtico"),
    )
    left, right = align(before, after, SORT_COLS)
    changed = changed_columns(left, right)
    assert not changed, f"design A features read data after train_end ({change}): {changed}"


# ---------------------------------------------------------------- design B


# SPEC R1 B: training cutoffs are spaced, ascending, keep train_end's weekday,
# and every c + HORIZON <= train_end
def test_training_cutoffs_stay_before_train_end():
    from favorita.features.direct import training_cutoffs

    train_end = pd.Timestamp("2017-07-31")
    cutoffs = training_cutoffs(train_end, n_cutoffs=8, step_days=7, horizon=HORIZON)

    assert len(cutoffs) == 8
    stamps = [pd.Timestamp(c) for c in cutoffs]
    assert stamps == sorted(stamps)
    assert all((b - a).days == 7 for a, b in zip(stamps, stamps[1:]))
    # Last cutoff is a whole number of weeks back: 7 * ceil(HORIZON / 7) days.
    assert stamps[-1] == train_end - pd.Timedelta(days=7 * -(-HORIZON // 7))
    assert all(c.day_of_week == train_end.day_of_week for c in stamps)
    assert all(c + pd.Timedelta(days=HORIZON) <= train_end for c in stamps)


def _asof(data, cutoff, sales=None, transactions=None, oil=None):
    from favorita.features.direct import build_asof_features

    return build_asof_features(
        data.sales if sales is None else sales,
        cutoff,
        horizon=HORIZON,
        stores_df=data.stores,
        holidays_df=data.holidays,
        oil_df=data.oil if oil is None else oil,
        transactions_df=data.transactions if transactions is None else transactions,
    )


# SPEC R1 B: h = date - cutoff in 1..HORIZON, exactly one row per series x h
def test_asof_features_horizon_and_row_grid(data):
    cutoff = pd.Timestamp("2017-03-31")
    out = _asof(data, cutoff)

    for col in ["date", "store_nbr", "family", "cutoff", "h", "sales", "onpromotion"]:
        assert col in out.columns, f"missing column {col}"
    assert set(out["h"].astype(int)) == set(range(1, HORIZON + 1))
    assert ((out["date"] - pd.Timestamp(cutoff)).dt.days == out["h"].astype(int)).all()
    n_series = data.sales[SERIES].drop_duplicates().shape[0]
    assert len(out) == n_series * HORIZON
    assert not out.duplicated([*SERIES, "h"]).any()


# SPEC R1 B: features for cutoff c do not change when data after c is perturbed
def test_asof_features_ignore_data_after_cutoff(data):
    cutoff = pd.Timestamp("2017-03-31")
    before = _asof(data, cutoff).drop(columns="sales")
    after = _asof(
        data,
        cutoff,
        sales=perturb_after(data.sales, cutoff, "sales"),
        transactions=perturb_after(data.transactions, cutoff, "transactions"),
        oil=perturb_after(data.oil, cutoff, "dcoilwtico"),
    ).drop(columns="sales")
    left, right = align(before, after, SORT_COLS)
    changed = changed_columns(left, right)
    assert not changed, f"as-of features read data after cutoff {cutoff.date()}: {changed}"


# ---------------------------------------------------------------- fold dataset


# SPEC R1 (both designs): train targets <= train_end, valid rows inside the window,
# no target/date/cutoff among the feature columns
@pytest.mark.parametrize("design", ["long_lag", "direct"])
def test_build_fold_dataset_respects_fold_boundaries(data, design):
    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(data.sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    train_df, valid_df, feature_columns = build_fold_dataset(
        data.sales,
        fold,
        design=design,
        n_cutoffs=4,
        step_days=7,
        horizon=HORIZON,
        stores_df=data.stores,
        holidays_df=data.holidays,
        oil_df=data.oil,
        transactions_df=data.transactions,
    )

    assert len(train_df) > 0 and len(valid_df) > 0
    assert (train_df["date"] <= fold["train_end"]).all()
    assert train_df["sales"].notna().all()
    assert valid_df["date"].between(fold["valid_start"], fold["valid_end"]).all()
    assert feature_columns
    assert not {"sales", "date", "cutoff"} & set(feature_columns)
    assert set(feature_columns) <= set(train_df.columns)
    assert set(feature_columns) <= set(valid_df.columns)
