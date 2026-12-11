"""Phase 2-3 acceptance tests: relative promotion features.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 5. rel_promo_W =
onpromotion on the target date / mean onpromotion of the series over the W
days ending at the cutoff (inclusive); NaN when that mean is 0 or undefined.
"""

import numpy as np
import pandas as pd

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

WINDOWS = (28, 56)
NO_PROMO = (2, "PRODUCE")  # no promotion up to train_end -> NaN


def _sales(data):
    sales = data.sales.copy()
    sales["onpromotion"] = sales["onpromotion"].astype(float)
    fold = build_validation_folds(sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    series = (sales["store_nbr"] == NO_PROMO[0]) & (sales["family"] == NO_PROMO[1])
    sales.loc[series & (sales["date"] <= fold["train_end"]), "onpromotion"] = 0.0
    return sales, fold


def _build(sales, fold, data, rel_promo=True):
    from favorita.features.options import FeatureOptions
    from favorita.features.presets import build_fold_dataset

    return build_fold_dataset(
        sales,
        fold,
        design="direct",
        n_cutoffs=4,
        step_days=7,
        horizon=HORIZON,
        stores_df=data.stores,
        options=FeatureOptions(rel_promo=rel_promo),
    )


def _expected(frame: pd.DataFrame, sales: pd.DataFrame, window: int) -> np.ndarray:
    promo = sales.set_index(["store_nbr", "family", "date"])["onpromotion"].sort_index()
    out = []
    for row in frame.itertuples():
        key = (int(row.store_nbr), str(row.family))
        series = promo.loc[key]
        start = row.cutoff - pd.Timedelta(days=window - 1)
        past = series.loc[(series.index >= start) & (series.index <= row.cutoff)]
        mean = past.mean() if len(past) else np.nan
        target = series.loc[pd.Timestamp(row.date)]
        out.append(np.nan if (not np.isfinite(mean) or mean == 0) else target / mean)
    return np.asarray(out, dtype=float)


# Contract 5: columns rel_promo_28 / rel_promo_56 present in frames and feature columns only when enabled
def test_rel_promo_columns(data):
    sales, fold = _sales(data)
    _, _, cols_off = _build(sales, fold, data, rel_promo=False)
    train, valid, cols = _build(sales, fold, data)
    names = [f"rel_promo_{w}" for w in WINDOWS]
    assert not set(names) & set(cols_off)
    assert set(names) <= set(cols)
    assert set(names) <= set(train.columns) and set(names) <= set(valid.columns)


# Contract 5: values follow the definition on training and validation rows; NaN when the mean is 0
def test_rel_promo_values(data):
    sales, fold = _sales(data)
    train, valid, _ = _build(sales, fold, data)
    for frame in (train, valid):
        assert frame["cutoff"].notna().all()
        for window in WINDOWS:
            actual = frame[f"rel_promo_{window}"].to_numpy(dtype=float)
            expected = _expected(frame, sales, window)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, equal_nan=True)
        no_promo = (frame["store_nbr"].astype(int) == NO_PROMO[0]) & (frame["family"].astype(str) == NO_PROMO[1])
        assert no_promo.any()
        assert frame.loc[no_promo, "rel_promo_28"].isna().all()


# Contract 5 leak check: onpromotion on dates in (cutoff, target) other than the target date is not read
def test_rel_promo_ignores_promotions_between_cutoff_and_target(data):
    sales, fold = _sales(data)
    _, valid_a, _ = _build(sales, fold, data)
    target = fold["train_end"] + pd.Timedelta(days=10)

    perturbed = sales.copy()
    between = (perturbed["date"] > fold["train_end"]) & (perturbed["date"] < target)
    perturbed.loc[between, "onpromotion"] = perturbed.loc[between, "onpromotion"] * 10 + 7
    _, valid_b, _ = _build(perturbed, fold, data)

    keys = ["store_nbr", "family"]
    a = valid_a.loc[valid_a["date"] == target].sort_values(keys)
    b = valid_b.loc[valid_b["date"] == target].sort_values(keys)
    assert len(a) > 0
    for window in WINDOWS:
        np.testing.assert_allclose(
            a[f"rel_promo_{window}"].to_numpy(dtype=float),
            b[f"rel_promo_{window}"].to_numpy(dtype=float),
            rtol=1e-9,
            equal_nan=True,
        )
