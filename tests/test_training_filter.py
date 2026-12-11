"""Phase 2-3 acceptance tests: training-row filters.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 3. Filters apply to the
training frame only; the validation frame is never filtered; sales after
``train_end`` never change the mask.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import perturb_after

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

DATES = pd.date_range("2017-01-01", "2017-03-31", freq="D")
TRAIN_END = pd.Timestamp("2017-03-20")
LZ_FIRST_SALE = pd.Timestamp("2017-02-11")
DEAD_LAST_SALE = pd.Timestamp("2017-01-20")
CLOSED = pd.Timestamp("2017-03-05")  # store 2 sells nothing, store 1 sells
ALL_CLOSED = pd.Timestamp("2017-03-12")  # no store sells: not a closure
CUTOFFS = pd.to_datetime(
    ["2017-02-01", "2017-02-10", "2017-02-11", "2017-02-16", "2017-02-17", "2017-03-03", "2017-03-10"]
)
N_H = 3


def _sales_value(date, store, family) -> float:
    if date == ALL_CLOSED:
        return 0.0
    if store == 2:
        return 0.0 if date == CLOSED else 10.0
    if family == "A":
        return 10.0
    if family == "LZ":
        return 5.0 if date >= LZ_FIRST_SALE else 0.0
    if family == "DEAD":
        return 5.0 if date <= DEAD_LAST_SALE else 0.0
    raise AssertionError(family)


SERIES = [(1, "A"), (1, "LZ"), (1, "DEAD"), (2, "B"), (2, "C")]


def _masked_sales() -> pd.DataFrame:
    rows = [(d, s, f, _sales_value(d, s, f)) for d in DATES for s, f in SERIES]
    sales = pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales"])
    sales.loc[sales["date"] > TRAIN_END, "sales"] = np.nan
    return sales


def _train_df() -> pd.DataFrame:
    rows = []
    for cutoff in CUTOFFS:
        for h in range(1, N_H + 1):
            date = cutoff + pd.Timedelta(days=h)
            for store, family in SERIES:
                rows.append((date, store, family, cutoff, h, _sales_value(date, store, family)))
    frame = pd.DataFrame(rows, columns=["date", "store_nbr", "family", "cutoff", "h", "sales"])
    return frame.sample(frac=1.0, random_state=0).reset_index(drop=True)


def _mask(filters, dead_window=28, train_df=None, masked_sales=None) -> np.ndarray:
    from favorita.features.training_filter import training_row_mask

    train_df = _train_df() if train_df is None else train_df
    masked_sales = _masked_sales() if masked_sales is None else masked_sales
    mask = training_row_mask(train_df, masked_sales, filters, dead_window)
    out = np.asarray(mask, dtype=bool)
    assert out.shape == (len(train_df),)
    return out


def _drop_leading_zeros(row) -> bool:
    return row.family == "LZ" and row.cutoff < LZ_FIRST_SALE


def _drop_closures(row) -> bool:
    return row.store_nbr == 2 and row.date == CLOSED


def _drop_dead(row, window: int) -> bool:
    days = pd.date_range(row.cutoff - pd.Timedelta(days=window - 1), row.cutoff, freq="D")
    return all(_sales_value(d, row.store_nbr, row.family) == 0 for d in days)


def _expected(drop) -> np.ndarray:
    return np.array([not drop(row) for row in _train_df().itertuples()])


# Contract 3: no filters keep every row
def test_no_filters_keep_every_row():
    assert _mask(()).all()


# Contract 3: leading_zeros drops rows of a series with no sale > 0 on or before the row's cutoff
def test_leading_zeros_filter():
    expected = _expected(_drop_leading_zeros)
    assert (~expected).sum() == 2 * N_H  # LZ at cutoffs Feb 1 and Feb 10
    np.testing.assert_array_equal(_mask(("leading_zeros",)), expected)


# Contract 3: closures drops rows whose store sells 0 on the target date while another store sells;
# a date when no store sells is not a closure
def test_closures_filter():
    expected = _expected(_drop_closures)
    assert (~expected).sum() > 0
    mask = _mask(("closures",))
    np.testing.assert_array_equal(mask, expected)
    on_all_closed = (_train_df()["date"] == ALL_CLOSED).to_numpy()
    assert on_all_closed.any() and mask[on_all_closed].all()


# Contract 3: dead_series drops rows whose series sold 0 on every day of the dead_window days up to the cutoff
@pytest.mark.parametrize("window", [28, 7])
def test_dead_series_filter(window):
    expected = _expected(lambda row: _drop_dead(row, window))
    mask = _mask(("dead_series",), dead_window=window)
    np.testing.assert_array_equal(mask, expected)


# Contract 3: dead_window boundary: a sale on the first day of the window keeps the series alive
def test_dead_series_window_boundary():
    frame = _train_df()
    mask = _mask(("dead_series",), dead_window=28)
    dead = (frame["family"] == "DEAD").to_numpy()
    at = lambda day: dead & (frame["cutoff"] == pd.Timestamp(day)).to_numpy()  # noqa: E731
    assert mask[at("2017-02-16")].all()  # window Jan 20 .. Feb 16 holds the Jan 20 sale
    assert not mask[at("2017-02-17")].any()  # window Jan 21 .. Feb 17 is all zero
    # A shorter window marks the series dead earlier.
    assert not _mask(("dead_series",), dead_window=7)[at("2017-02-01")].any()
    assert mask[at("2017-02-01")].all()


# Contract 3: filters combine as the union of their drops
def test_filters_combine():
    expected = _expected(
        lambda row: _drop_leading_zeros(row) or _drop_closures(row) or _drop_dead(row, 28)
    )
    mask = _mask(("leading_zeros", "closures", "dead_series"))
    np.testing.assert_array_equal(mask, expected)


# --- integration through build_fold_dataset ---------------------------------

ALL_FILTERS = ("leading_zeros", "closures", "dead_series")


def _prepared_sales(data):
    """Synthetic panel with a store closure, a late-starting series and a dead series."""

    sales = data.sales.copy()
    fold = build_validation_folds(sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    closed = pd.Timestamp("2017-03-20")
    sales.loc[(sales["store_nbr"] == 2) & (sales["date"] == closed), "sales"] = 0.0
    sales.loc[(sales["store_nbr"] == 1) & (sales["date"] == closed), "sales"] = 50.0
    late = (sales["store_nbr"] == 1) & (sales["family"] == "PRODUCE")
    sales.loc[late & (sales["date"] <= "2017-03-12"), "sales"] = 0.0
    sales.loc[late & (sales["date"] > "2017-03-12"), "sales"] = 30.0
    dead = (sales["store_nbr"] == 2) & (sales["family"] == "PRODUCE")
    sales.loc[dead & (sales["date"] >= "2017-01-15"), "sales"] = 0.0
    return sales, fold, closed


def _dataset(sales, fold, data, options=None):
    from favorita.features.presets import build_fold_dataset

    return build_fold_dataset(
        sales,
        fold,
        design="direct",
        n_cutoffs=4,
        step_days=7,
        horizon=HORIZON,
        stores_df=data.stores,
        options=options,
    )


def _series_rows(frame, store, family):
    return frame.loc[
        (frame["store_nbr"].astype(int) == store) & (frame["family"].astype(str) == family)
    ]


# Contract 3: build_fold_dataset filters the training frame only; validation frame unchanged
def test_build_fold_dataset_filters_training_only(data):
    from favorita.features.options import FeatureOptions

    sales, fold, closed = _prepared_sales(data)
    train_full, valid_full, cols_full = _dataset(sales, fold, data)
    train, valid, cols = _dataset(sales, fold, data, FeatureOptions(train_filters=ALL_FILTERS))

    assert cols == cols_full
    pd.testing.assert_frame_equal(valid.reset_index(drop=True), valid_full.reset_index(drop=True))
    assert 0 < len(train) < len(train_full)

    keys = ["cutoff", "date", "store_nbr", "family"]
    kept = train[keys].astype({"store_nbr": int, "family": str}).apply(tuple, axis=1)
    full = set(train_full[keys].astype({"store_nbr": int, "family": str}).apply(tuple, axis=1))
    assert set(kept) <= full

    store2 = train.loc[train["store_nbr"].astype(int) == 2]
    assert not (store2["date"] == closed).any(), "closure rows of store 2 kept"
    late = _series_rows(train, 1, "PRODUCE")
    assert (late["cutoff"] > pd.Timestamp("2017-03-12")).all(), "leading-zero rows kept"
    assert len(_series_rows(train, 2, "PRODUCE")) == 0, "dead series kept in training"
    assert len(_series_rows(valid, 2, "PRODUCE")) > 0, "dead series removed from validation"


# Contract 3 leak check: sales after train_end change neither the training frame nor the valid features
def test_training_filters_ignore_sales_after_train_end(data):
    from favorita.features.options import FeatureOptions

    sales, fold, _ = _prepared_sales(data)
    options = FeatureOptions(train_filters=ALL_FILTERS)
    train_a, valid_a, cols_a = _dataset(sales, fold, data, options)
    perturbed = perturb_after(sales, fold["train_end"], "sales")
    perturbed.loc[perturbed["date"] > fold["train_end"], "sales"] = 0.0  # every store "closed" later
    train_b, valid_b, cols_b = _dataset(perturbed, fold, data, options)

    assert cols_a == cols_b
    pd.testing.assert_frame_equal(train_a.reset_index(drop=True), train_b.reset_index(drop=True))
    pd.testing.assert_frame_equal(
        valid_a.drop(columns="sales").reset_index(drop=True),
        valid_b.drop(columns="sales").reset_index(drop=True),
    )
