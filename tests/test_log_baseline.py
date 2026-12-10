"""Log-space weekday-profile baseline (R3 review M1).

The arithmetic seasonal average is a weak reference for an RMSLE metric, so
the baseline set gains ``log_weekday_profile``: a recent log1p level plus a
weekday profile in log1p space, mapped back with expm1 and clipped at 0.
"""

import numpy as np
import pandas as pd

from favorita.models.contracts import ModelDataset

LEVEL_DAYS = 14
PROFILE_DAYS = 56
HORIZON = 7
WEEKDAY_FACTORS = np.array([1.0, 1.2, 0.9, 1.1, 1.5, 2.5, 3.0])  # Mon..Sun


def _predict(train_df, valid_df, target_col="sales"):
    from favorita.models.baseline import LogWeekdayProfileBaseline

    model = LogWeekdayProfileBaseline(target_col=target_col).fit(train_df)
    return np.asarray(model.predict(valid_df), dtype=float)


def _series(store, family, dates, base, shift_days=LEVEL_DAYS, shift=2.0):
    """Daily sales with a weekday pattern and a level shift in the last days."""

    sales = base * WEEKDAY_FACTORS[dates.day_of_week.to_numpy()]
    sales = sales.astype(float)
    sales[-shift_days:] *= shift
    return pd.DataFrame(
        {
            "date": dates,
            "store_nbr": store,
            "family": family,
            "sales": sales,
            "onpromotion": 0,
        }
    )


def _valid_frame(store, family, cutoff, horizon=HORIZON, sales=0.0):
    dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "store_nbr": store,
            "family": family,
            "sales": sales,
            "onpromotion": 0,
        }
    )


def _hand_prediction(sales, dows, valid_dows):
    """Independent numpy implementation of the spec for one gap-free series."""

    log_sales = np.log1p(sales)
    level = log_sales[-LEVEL_DAYS:].mean()
    window_log = log_sales[-PROFILE_DAYS:]
    window_dow = dows[-PROFILE_DAYS:]
    window_mean = window_log.mean()
    profile = np.zeros(7)
    for d in range(7):
        mask = window_dow == d
        if mask.any():
            profile[d] = window_log[mask].mean() - window_mean
    return np.clip(np.expm1(level + profile[valid_dows]), 0.0, None)


def test_log_weekday_profile_matches_hand_computation():
    # R3 review M1: exact log-level + log-weekday-profile arithmetic on a toy series.
    dates = pd.date_range("2017-01-02", periods=70, freq="D")  # starts on a Monday
    train_df = _series(1, "GROCERY I", dates, base=10.0)
    cutoff = dates[-1]
    valid_df = _valid_frame(1, "GROCERY I", cutoff)

    expected = _hand_prediction(
        train_df["sales"].to_numpy(),
        dates.day_of_week.to_numpy(),
        valid_df["date"].dt.day_of_week.to_numpy(),
    )
    preds = _predict(train_df, valid_df)

    assert preds.shape == (len(valid_df),)
    np.testing.assert_allclose(preds, expected, rtol=0, atol=1e-9)
    # Sanity: the level shift and the weekday pattern both reach the forecast.
    assert preds.max() / preds.min() > 2.0
    arithmetic_seasonal = train_df["sales"].to_numpy()[-7:]
    assert not np.allclose(preds, arithmetic_seasonal)


def test_log_weekday_profile_ignores_valid_target_values():
    # R3 review M1: only train rows on or before the cutoff are used; valid sales are never read.
    dates = pd.date_range("2017-01-02", periods=70, freq="D")
    train_df = _series(1, "GROCERY I", dates, base=10.0)
    cutoff = dates[-1]
    valid_a = _valid_frame(1, "GROCERY I", cutoff, sales=0.0)
    valid_b = valid_a.copy()
    valid_b["sales"] = np.random.default_rng(0).uniform(0, 1e6, len(valid_b))

    np.testing.assert_array_equal(_predict(train_df, valid_a), _predict(train_df, valid_b))


def test_log_weekday_profile_ignores_history_older_than_profile_window():
    # R3 review M1: history older than the 56-day window does not change predictions.
    dates = pd.date_range("2017-01-02", periods=70, freq="D")
    train_df = _series(1, "GROCERY I", dates, base=10.0)
    cutoff = dates[-1]
    valid_df = _valid_frame(1, "GROCERY I", cutoff)

    altered = train_df.copy()
    old = altered["date"] <= cutoff - pd.Timedelta(days=PROFILE_DAYS)
    altered.loc[old, "sales"] = 9999.0

    np.testing.assert_allclose(
        _predict(train_df, valid_df), _predict(altered, valid_df), rtol=0, atol=1e-9
    )


def test_log_weekday_profile_series_are_independent_and_unknown_gets_global_mean():
    # R3 review M1: per-series predictions; a series absent from train falls back to the global train mean.
    dates = pd.date_range("2017-01-02", periods=70, freq="D")
    s1 = _series(1, "GROCERY I", dates, base=10.0)
    s2 = _series(2, "BEVERAGES", dates, base=500.0, shift=0.5)
    train_df = pd.concat([s1, s2], ignore_index=True)
    cutoff = dates[-1]
    valid_df = pd.concat(
        [
            _valid_frame(1, "GROCERY I", cutoff),
            _valid_frame(2, "BEVERAGES", cutoff),
            _valid_frame(3, "DAIRY", cutoff),
        ],
        ignore_index=True,
    )
    valid_dows = valid_df["date"].dt.day_of_week.to_numpy()
    dows = dates.day_of_week.to_numpy()

    preds = _predict(train_df, valid_df)
    assert preds.shape == (len(valid_df),)

    for store, frame in [(1, s1), (2, s2)]:
        mask = (valid_df["store_nbr"] == store).to_numpy()
        expected = _hand_prediction(frame["sales"].to_numpy(), dows, valid_dows[mask])
        np.testing.assert_allclose(preds[mask], expected, rtol=0, atol=1e-9)

    # Single-series predictions equal the multi-series ones (no cross-talk).
    alone = _predict(s1, valid_df.loc[valid_df["store_nbr"] == 1].reset_index(drop=True))
    np.testing.assert_allclose(
        preds[(valid_df["store_nbr"] == 1).to_numpy()], alone, rtol=0, atol=1e-9
    )

    unknown = (valid_df["store_nbr"] == 3).to_numpy()
    np.testing.assert_allclose(
        preds[unknown], train_df["sales"].mean(), rtol=0, atol=1e-9
    )


def test_log_weekday_profile_missing_weekday_gets_zero_profile():
    # R3 review M1: a weekday with no rows in the 56-day window gets profile 0.
    dates = pd.date_range("2017-01-02", periods=70, freq="D")
    train_df = _series(1, "GROCERY I", dates, base=10.0)
    train_df = train_df.loc[train_df["date"].dt.day_of_week != 6].reset_index(drop=True)
    cutoff = train_df["date"].max()  # the Saturday before the last (dropped) Sunday
    valid_df = _valid_frame(1, "GROCERY I", cutoff)

    log_sales = np.log1p(train_df["sales"].to_numpy())
    tdates = train_df["date"]
    level = log_sales[(tdates > cutoff - pd.Timedelta(days=LEVEL_DAYS)).to_numpy()].mean()
    in_window = (tdates > cutoff - pd.Timedelta(days=PROFILE_DAYS)).to_numpy()
    window_log = log_sales[in_window]
    window_dow = tdates.dt.day_of_week.to_numpy()[in_window]
    profile = np.zeros(7)
    for d in range(7):
        if (window_dow == d).any():
            profile[d] = window_log[window_dow == d].mean() - window_log.mean()
    assert profile[6] == 0.0
    expected = np.clip(
        np.expm1(level + profile[valid_df["date"].dt.day_of_week.to_numpy()]), 0, None
    )

    np.testing.assert_allclose(_predict(train_df, valid_df), expected, rtol=0, atol=1e-9)


def test_log_weekday_profile_factory_fit_predict_lifecycle():
    # R3 review M1: registered in ModelRegistry and usable through BaselineModel fit/predict.
    from favorita.models.baseline import BaselineModel
    from favorita.models.factory import ModelFactory

    dates = pd.date_range("2017-01-02", periods=70, freq="D")
    train_df = _series(1, "GROCERY I", dates, base=10.0)
    valid_df = _valid_frame(1, "GROCERY I", dates[-1])

    model = ModelFactory.create(
        {
            "model_name": "log_weekday_profile",
            "model_family": "baseline",
            "params": {"target_col": "sales"},
        }
    )
    assert isinstance(model, BaselineModel)
    assert model.get_metadata()["model_family"] == "baseline"

    train_data = ModelDataset(
        features=train_df[["onpromotion"]],
        target=train_df["sales"],
        frame=train_df,
    )
    valid_data = ModelDataset(
        features=valid_df[["onpromotion"]],
        target=valid_df["sales"],
        frame=valid_df,
    )
    model.fit(train_data=train_data, valid_data=valid_data)
    preds = np.asarray(model.predict(valid_data), dtype=float)

    np.testing.assert_allclose(preds, _predict(train_df, valid_df), rtol=0, atol=1e-12)


def test_log_weekday_profile_in_r1_baselines():
    # R3 review M1: the experiment runners iterate over it.
    from favorita.experiments.r1_designs import BASELINES

    assert "log_weekday_profile" in BASELINES


def test_log_weekday_profile_all_zero_series_predicts_zero():
    # R3 review M1: an all-zero series stays at 0 (expm1(0) = 0, no negative output).
    dates = pd.date_range("2017-01-02", periods=70, freq="D")
    train_df = _series(1, "GROCERY I", dates, base=0.0)
    valid_df = _valid_frame(1, "GROCERY I", dates[-1])

    preds = _predict(train_df, valid_df)
    np.testing.assert_allclose(preds, 0.0, atol=1e-12)
    assert (preds >= 0).all()
