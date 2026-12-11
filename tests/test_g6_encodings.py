"""R4 acceptance tests: G6 encodings (last-year sales, family and store means).

Source: docs/plans/active/r4-measured-improvement.md, "Contracts (Lead,
2026-12-10)" item 4. The default conftest panel has only 120 days, so the
value and leakage checks use a longer panel (2 stores x 2 families x 430
days) to reach back 364+ days.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import FAMILIES, STORES, changed_columns, perturb_after

from favorita.validation.folds import build_validation_folds

from favorita.config import HORIZON
N_CUTOFFS = 4
LONG_DAYS = 430  # 364+ days back from the earliest training date (cutoff offset 21 days)
G6 = {"sales_ly", "sales_ly_mean_7", "family_mean_28", "store_mean_28"}
FRAME_KEYS = ["cutoff", "date", "store_nbr", "family"]


def _long_sales(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=LONG_DAYS, freq="D")
    sales = pd.MultiIndex.from_product(
        [dates, STORES, FAMILIES], names=["date", "store_nbr", "family"]
    ).to_frame(index=False)
    sales["sales"] = np.round(rng.uniform(0, 200, len(sales)), 2)
    sales.loc[rng.random(len(sales)) < 0.1, "sales"] = 0.0
    sales["onpromotion"] = rng.integers(0, 5, len(sales)).astype(int)
    sales["store_nbr"] = sales["store_nbr"].astype(int)
    sales["family"] = sales["family"].astype(str)
    return sales


def _build(sales, stores_df, **kwargs):
    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    train_df, valid_df, columns = build_fold_dataset(
        sales,
        fold,
        design="direct",
        n_cutoffs=N_CUTOFFS,
        step_days=7,
        horizon=HORIZON,
        stores_df=stores_df,
        **kwargs,
    )
    return fold, train_df, valid_df, columns


def _lookup(sales: pd.DataFrame) -> dict:
    return {
        (pd.Timestamp(r.date), int(r.store_nbr), str(r.family)): float(r.sales)
        for r in sales.itertuples()
    }


def _key(row) -> tuple:
    return int(row.store_nbr), str(row.family)


# Contract 4: G6 column names live in r4_ablation.G6_COLUMNS; FEATURE_GROUPS unchanged
def test_g6_columns_live_outside_r3_feature_groups():
    from favorita.experiments.r3_results import FEATURE_GROUPS
    from favorita.experiments.r4_ablation import G6_COLUMNS

    assert set(G6_COLUMNS) == G6
    assert list(FEATURE_GROUPS) == ["G1", "G2", "G3", "G4", "G5"]
    in_groups = {c for columns in FEATURE_GROUPS.values() for c in columns}
    assert not (in_groups & G6)


# Contract 4: default encodings=False keeps the R3 columns exactly
def test_encodings_false_keeps_r3_columns(data):
    _, train_default, valid_default, cols_default = _build(data.sales, data.stores)
    _, train_off, valid_off, cols_off = _build(data.sales, data.stores, encodings=False)

    assert cols_off == cols_default
    assert not (set(cols_off) & G6)
    assert list(train_off.columns) == list(train_default.columns)
    pd.testing.assert_frame_equal(train_off, train_default)
    pd.testing.assert_frame_equal(valid_off, valid_default)


# Contract 4: encodings=True adds exactly the G6 columns to frames and feature list
def test_encodings_true_adds_g6_columns(data):
    _, _, _, cols_default = _build(data.sales, data.stores)
    _, train_df, valid_df, cols = _build(data.sales, data.stores, encodings=True)

    assert set(cols) == set(cols_default) | G6
    for name, frame in (("train", train_df), ("valid", valid_df)):
        missing = G6 - set(frame.columns)
        assert not missing, f"{name} lacks {sorted(missing)}"


# Contract 4: NaN when the history does not reach back (120-day panel < 364 days)
def test_last_year_encodings_are_nan_without_history(data):
    _, train_df, valid_df, _ = _build(data.sales, data.stores, encodings=True)
    for frame in (train_df, valid_df):
        assert frame["sales_ly"].isna().all()
        assert frame["sales_ly_mean_7"].isna().all()
        # Cross-series means only need 28 days of history, which the panel has.
        assert frame["family_mean_28"].notna().any()
        assert frame["store_mean_28"].notna().any()


# Contract 4: sales_ly = sales on date - 364; sales_ly_mean_7 = mean over date - 367 .. date - 361
def test_last_year_encodings_match_hand_lookup(data):
    sales = _long_sales()
    _, train_df, valid_df, _ = _build(sales, data.stores, encodings=True)
    lookup = _lookup(sales)

    for frame in (train_df, valid_df):
        assert len(frame) > 0
        for row in frame.itertuples():
            date = pd.Timestamp(row.date)
            store, family = _key(row)
            expected_ly = lookup[(date - pd.Timedelta(days=364), store, family)]
            expected_mean = np.mean(
                [lookup[(date - pd.Timedelta(days=d), store, family)] for d in range(361, 368)]
            )
            assert row.sales_ly == pytest.approx(expected_ly, rel=1e-5, abs=1e-4)
            assert row.sales_ly_mean_7 == pytest.approx(expected_mean, rel=1e-5, abs=1e-4)


# Contract 4: family_mean_28 / store_mean_28 = mean of sales_mean_28 over the family's
# stores / the store's families, as of the cutoff
def test_cross_series_means_match_sales_mean_28(data):
    sales = _long_sales()
    _, train_df, valid_df, _ = _build(sales, data.stores, encodings=True)

    for frame in (train_df, valid_df):
        series = frame.drop_duplicates(["cutoff", "store_nbr", "family"]).copy()
        series["store_nbr"] = series["store_nbr"].astype(int)
        series["family"] = series["family"].astype(str)
        fam = series.groupby(["cutoff", "family"])["sales_mean_28"].mean()
        store = series.groupby(["cutoff", "store_nbr"])["sales_mean_28"].mean()
        for row in frame.itertuples():
            s, f = _key(row)
            assert row.family_mean_28 == pytest.approx(fam[(row.cutoff, f)], rel=1e-5)
            assert row.store_mean_28 == pytest.approx(store[(row.cutoff, s)], rel=1e-5)


# Contract 4: changing any sales after train_end leaves every G6 value unchanged (train and valid)
def test_g6_values_ignore_sales_after_train_end(data):
    sales = _long_sales()
    fold, train_before, valid_before, _ = _build(sales, data.stores, encodings=True)
    _, train_after, valid_after, _ = _build(
        perturb_after(sales, fold["train_end"], "sales"), data.stores, encodings=True
    )

    g6 = sorted(G6)
    for name, before, after in (
        ("train", train_before, train_after),
        ("valid", valid_before, valid_after),
    ):
        left = before.sort_values(FRAME_KEYS).reset_index(drop=True)
        right = after.sort_values(FRAME_KEYS).reset_index(drop=True)
        assert left[FRAME_KEYS].equals(right[FRAME_KEYS]), f"{name} rows differ"
        changed = changed_columns(left[g6], right[g6])
        assert not changed, f"{name} G6 columns use sales after train_end: {changed}"
