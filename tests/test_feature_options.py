"""Phase 2-3 acceptance tests: FeatureOptions and R3 parity.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 2. ``options=None`` or
``FeatureOptions()`` must give exactly the frames and columns built today.
"""

import dataclasses

import pandas as pd
import pytest

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

DESIGNS = ["direct", "long_lag"]


def _fold(sales):
    return build_validation_folds(sales, n_folds=1, horizon_days=HORIZON).iloc[0]


def _dataset(data, design="direct", **kwargs):
    from favorita.features.presets import build_fold_dataset

    return build_fold_dataset(
        data.sales,
        _fold(data.sales),
        design=design,
        n_cutoffs=4,
        step_days=7,
        horizon=HORIZON,
        stores_df=data.stores,
        holidays_df=data.holidays,
        oil_df=data.oil,
        transactions_df=data.transactions,
        **kwargs,
    )


def _assert_same(left, right):
    train_a, valid_a, cols_a = left
    train_b, valid_b, cols_b = right
    assert cols_a == cols_b
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(valid_a, valid_b)


# Contract 2: frozen dataclass, every option off by default
def test_feature_options_defaults_and_frozen():
    from favorita.features.options import FeatureOptions

    options = FeatureOptions()
    assert dataclasses.is_dataclass(options)
    assert options.train_filters == ()
    assert options.dead_window == 28
    for name in ("pay_cycle", "rel_promo", "quake", "clean_outliers", "encodings"):
        assert getattr(options, name) is False, name
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.pay_cycle = True  # type: ignore[misc]


# Contract 2: options are hashable values (frozen) and compare by value
def test_feature_options_value_semantics():
    from favorita.features.options import FeatureOptions

    a = FeatureOptions(train_filters=("closures",), pay_cycle=True)
    b = FeatureOptions(train_filters=("closures",), pay_cycle=True)
    assert a == b and hash(a) == hash(b)
    assert a != FeatureOptions()


# Contract 2 (R3 parity): options=None and FeatureOptions() give today's frames and columns
@pytest.mark.parametrize("design", DESIGNS)
def test_build_fold_dataset_parity_with_default_options(data, design):
    from favorita.features.options import FeatureOptions

    today = _dataset(data, design)
    _assert_same(today, _dataset(data, design, options=None))
    _assert_same(today, _dataset(data, design, options=FeatureOptions()))


# Contract 2 (R3 parity): build_fold_features accepts options and is unchanged by the defaults
@pytest.mark.parametrize("design", DESIGNS)
def test_build_fold_features_parity_with_default_options(data, design):
    from favorita.features import build_fold_features
    from favorita.features.options import FeatureOptions

    train_end = _fold(data.sales)["train_end"]
    kwargs = dict(design=design, transactions_df=data.transactions, oil_df=data.oil)
    today = build_fold_features(data.sales, train_end, **kwargs)
    for options in (None, FeatureOptions()):
        pd.testing.assert_frame_equal(today, build_fold_features(data.sales, train_end, options=options, **kwargs))


# Contract 2: the existing encodings= keyword keeps working and matches FeatureOptions(encodings=True)
def test_encodings_keyword_still_works(data):
    from favorita.features.options import FeatureOptions

    by_keyword = _dataset(data, encodings=True)
    assert {"sales_ly", "sales_ly_mean_7", "family_mean_28", "store_mean_28"} <= set(by_keyword[2])
    _assert_same(by_keyword, _dataset(data, options=FeatureOptions(encodings=True)))


# Contract 2: an unknown training filter name is rejected
def test_unknown_train_filter_rejected(data):
    from favorita.features.options import FeatureOptions

    with pytest.raises((ValueError, KeyError)):
        _dataset(data, options=FeatureOptions(train_filters=("not_a_filter",)))
