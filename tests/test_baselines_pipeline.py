"""Lag baseline fix (SPEC R3, first bullet) and horizon_day in fold predictions (plan Phase 5)."""

import numpy as np
import pandas as pd
import pytest

from favorita.models.baseline import LagBaseline
from favorita.pipeline import run_model_across_folds
from favorita.validation.folds import build_validation_folds

from favorita.config import HORIZON


def _lag_frames():
    """Two series with a distinct value on every day, so each source date is identifiable."""

    dates = pd.date_range("2017-01-01", periods=60, freq="D")
    frames = []
    for store, offset in [(1, 0.0), (2, 1000.0)]:
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "store_nbr": store,
                    "family": "GROCERY I",
                    "sales": offset + np.arange(1, len(dates) + 1, dtype=float),
                    "onpromotion": 0,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    cutoff = dates[-1] - pd.Timedelta(days=HORIZON)
    train_df = df.loc[df["date"] <= cutoff].reset_index(drop=True)
    valid_df = df.loc[df["date"] > cutoff].reset_index(drop=True)
    return df, train_df, valid_df, cutoff


def _prediction_for(train_df, valid_df, lag_days, h, store):
    preds = np.asarray(LagBaseline(lag_days=lag_days).fit(train_df).predict(valid_df), dtype=float)
    assert len(preds) == len(valid_df)
    cutoff = train_df["date"].max()
    target = cutoff + pd.Timedelta(days=h)
    pos = np.flatnonzero(
        ((valid_df["date"] == target) & (valid_df["store_nbr"] == store)).to_numpy()
    )
    assert len(pos) == 1
    return preds[pos[0]], target


# SPEC R3: lag_7 on forecast day 10 uses the latest same-weekday value on or before
# the cutoff (date - 14), not the global mean
@pytest.mark.parametrize("store", [1, 2])
def test_predict_lag7_on_day_10_uses_same_weekday_before_cutoff(store):
    df, train_df, valid_df, _ = _lag_frames()
    pred, target = _prediction_for(train_df, valid_df, 7, 10, store)
    lookup = df.set_index(["date", "store_nbr"])["sales"]
    expected = lookup[(target - pd.Timedelta(days=14), store)]
    assert pred == pytest.approx(expected)
    assert pred != pytest.approx(train_df["sales"].mean())


# SPEC R3: within the first lag period the plain lag applies (day 3 -> date - 7)
@pytest.mark.parametrize("store", [1, 2])
def test_predict_lag7_on_day_3_uses_date_minus_7(store):
    df, train_df, valid_df, _ = _lag_frames()
    pred, target = _prediction_for(train_df, valid_df, 7, 3, store)
    lookup = df.set_index(["date", "store_nbr"])["sales"]
    assert pred == pytest.approx(lookup[(target - pd.Timedelta(days=7), store)])


def _frames_in(result):
    if isinstance(result, pd.DataFrame):
        return [result]
    if isinstance(result, dict):
        return [v for v in result.values() if isinstance(v, pd.DataFrame)]
    if isinstance(result, (tuple, list)):
        return [v for v in result if isinstance(v, pd.DataFrame)]
    return []


# Plan Phase 5 / SPEC R3 (error by horizon day): prediction table carries horizon_day 1..15
def test_run_model_across_folds_adds_horizon_day(data):
    sales = data.sales
    fold_table = build_validation_folds(sales, n_folds=2, horizon_days=HORIZON)
    model_config = {"model_family": "baseline", "model_name": "naive"}

    result = run_model_across_folds(
        sales,
        fold_table,
        ["onpromotion"],
        "sales",
        model_config,
    )

    tables = [f for f in _frames_in(result) if "date" in f.columns]
    assert tables, "no prediction table (frame with a date column) was returned"
    predictions = tables[0]
    assert "horizon_day" in predictions.columns, (
        f"prediction table has no horizon_day: {list(predictions.columns)}"
    )
    assert set(predictions["horizon_day"].astype(int)) == set(range(1, HORIZON + 1))
    if "fold_id" in predictions.columns:
        train_end = predictions["fold_id"].map(fold_table.set_index("fold_id")["train_end"])
        assert ((predictions["date"] - train_end).dt.days == predictions["horizon_day"]).all()
