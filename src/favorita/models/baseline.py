"""Hand-written baseline forecasters.

The public API is the ``*Baseline`` classes, created through ``ModelFactory``;
the ``_predict_*`` functions are their implementation.
"""


import numpy as np
import pandas as pd

from .contracts import BaseModel, ModelDataset


# Every validation row gets mean(sales) from training.
def _predict_global_mean(
    train_df,
    valid_df,
    target_col,
):
    global_mean = train_df[
        target_col
    ].mean()

    baseline_prediction_arr = np.full(
        len(valid_df),
        global_mean,
        dtype=float,
    )

    return baseline_prediction_arr


# Use the last known value of each (store_nbr, family).
def _predict_naive(
    train_df,
    valid_df,
    target_col,
):
    train_work = train_df.copy()
    valid_work = valid_df.copy()

    train_work["date"] = pd.to_datetime(
        train_work["date"]
    )

    valid_work["date"] = pd.to_datetime(
        valid_work["date"]
    )

    train_work = train_work.sort_values(
        [
            "store_nbr",
            "family",
            "date",
        ]
    )

    last_value_table = (
        train_work
        .groupby(
            [
                "store_nbr",
                "family",
            ],
            observed=True,
        )[target_col]
        .last()
    )

    global_mean = train_work[
        target_col
    ].mean()

    baseline_prediction_arr = (
        valid_work[
            [
                "store_nbr",
                "family",
            ]
        ]
        .merge(
            last_value_table.rename(
                "last_value"
            ).reset_index(),
            on=[
                "store_nbr",
                "family",
            ],
            how="left",
        )["last_value"]
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )

    return baseline_prediction_arr


def _predict_lag(
    train_df,
    valid_df,
    target_col,
    lag_days,
):
    train_work = train_df.copy()
    valid_work = valid_df.copy()

    train_work["date"] = pd.to_datetime(
        train_work["date"]
    )

    valid_work["date"] = pd.to_datetime(
        valid_work["date"]
    )

    # --------------------------------------------------------
    # History lookup
    # --------------------------------------------------------

    history_table = train_work[
        [
            "date",
            "store_nbr",
            "family",
            target_col,
        ]
    ].copy()

    history_table = history_table.rename(
        columns={
            target_col: "historical_value"
        }
    )

    # --------------------------------------------------------
    # Target source date
    # --------------------------------------------------------

    # With cutoff = last training date and h = (date - cutoff).days, read the
    # latest same-phase value on or before the cutoff:
    # source = date - lag_days * ceil(h / lag_days). For h <= lag_days this is
    # the plain lag; beyond it, e.g. lag_7 on day 10, it is date - 14.
    cutoff = train_work["date"].max()
    horizon = (valid_work["date"] - cutoff).dt.days.clip(lower=1)
    periods = np.ceil(horizon / lag_days).astype("int64")
    valid_work["source_date"] = (
        valid_work["date"]
        - pd.to_timedelta(periods * lag_days, unit="D")
    )

    # --------------------------------------------------------
    # Lookup historical value
    # --------------------------------------------------------

    prediction_df = valid_work[
        [
            "date",
            "store_nbr",
            "family",
            "source_date",
        ]
    ].merge(
        history_table,
        left_on=[
            "source_date",
            "store_nbr",
            "family",
        ],
        right_on=[
            "date",
            "store_nbr",
            "family",
        ],
        how="left",
        suffixes=(
            "",
            "_history",
        ),
    )

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    global_mean = train_work[
        target_col
    ].mean()

    baseline_prediction_arr = (
        prediction_df[
            "historical_value"
        ]
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )

    return baseline_prediction_arr


def _predict_store_family_mean(
    train_df,
    valid_df,
    target_col,
):
    group_mean_table = (
        train_df
        .groupby(
            [
                "store_nbr",
                "family",
            ],
            observed=True,
        )[target_col]
        .mean()
        .reset_index()
        .rename(
            columns={
                target_col: "group_mean"
            }
        )
    )

    global_mean = train_df[
        target_col
    ].mean()

    prediction_df = valid_df[
        [
            "store_nbr",
            "family",
        ]
    ].merge(
        group_mean_table,
        on=[
            "store_nbr",
            "family",
        ],
        how="left",
    )

    prediction_df["group_mean"] = (
        prediction_df["group_mean"]
        .fillna(global_mean)
    )

    baseline_prediction_arr = (
        prediction_df[
            "group_mean"
        ]
        .to_numpy(dtype=float)
    )

    return (
        baseline_prediction_arr,
        group_mean_table,
    )


# For each (store_nbr, family, weekday), average up to SEASONAL_WINDOW most recent training observations.
def _predict_seasonal_average(
    train_df,
    valid_df,
    target_col,
    seasonal_window=4,
):
    train_work = train_df.copy()
    valid_work = valid_df.copy()

    train_work["date"] = pd.to_datetime(
        train_work["date"]
    )

    valid_work["date"] = pd.to_datetime(
        valid_work["date"]
    )

    train_work["weekday"] = (
        train_work["date"].dt.day_of_week
    )

    valid_work["weekday"] = (
        valid_work["date"].dt.day_of_week
    )

    # --------------------------------------------------------
    # Sort history
    # --------------------------------------------------------

    train_work = train_work.sort_values(
        [
            "store_nbr",
            "family",
            "weekday",
            "date",
        ]
    )

    # --------------------------------------------------------
    # Take latest seasonal observations
    # --------------------------------------------------------

    seasonal_table = (
        train_work
        .groupby(
            [
                "store_nbr",
                "family",
                "weekday",
            ],
            observed=True,
        )
        .tail(seasonal_window)
        .groupby(
            [
                "store_nbr",
                "family",
                "weekday",
            ],
            observed=True,
        )[target_col]
        .mean()
        .reset_index()
        .rename(
            columns={
                target_col: "seasonal_mean"
            }
        )
    )

    # --------------------------------------------------------
    # Merge into validation
    # --------------------------------------------------------

    prediction_df = valid_work[
        [
            "store_nbr",
            "family",
            "weekday",
        ]
    ].merge(
        seasonal_table,
        on=[
            "store_nbr",
            "family",
            "weekday",
        ],
        how="left",
    )

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    global_mean = train_work[
        target_col
    ].mean()

    prediction_df["seasonal_mean"] = (
        prediction_df["seasonal_mean"]
        .fillna(global_mean)
    )

    baseline_prediction_arr = (
        prediction_df[
            "seasonal_mean"
        ]
        .to_numpy(dtype=float)
    )

    return (
        baseline_prediction_arr,
        seasonal_table,
    )


# Recent log1p level plus a weekday profile in log1p space, mapped back with expm1.
# cutoff = last training date; level = mean log1p over cutoff-13..cutoff;
# profile[dow] = mean log1p of that weekday minus mean log1p over cutoff-55..cutoff.
def _predict_log_weekday_profile(
    train_df,
    valid_df,
    target_col,
    level_days=14,
    profile_days=56,
):
    keys = ["store_nbr", "family"]

    train_dates = pd.to_datetime(train_df["date"])
    cutoff = train_dates.max()

    profile_mask = (
        (train_dates > cutoff - pd.Timedelta(days=profile_days))
        & (train_dates <= cutoff)
    ).to_numpy()
    window = train_df.loc[profile_mask, keys].copy()
    window["log_value"] = np.log1p(
        train_df.loc[profile_mask, target_col].to_numpy(dtype=float)
    )
    window_dates = train_dates[profile_mask]
    window["weekday"] = window_dates.dt.day_of_week.to_numpy()
    in_level = (
        window_dates > cutoff - pd.Timedelta(days=level_days)
    ).to_numpy()

    level_table = (
        window.loc[in_level]
        .groupby(keys, observed=True)["log_value"]
        .mean()
        .rename("level")
    )
    window_mean = (
        window.groupby(keys, observed=True)["log_value"]
        .mean()
        .rename("window_mean")
    )
    profile_table = (
        window.groupby(keys + ["weekday"], observed=True)["log_value"]
        .mean()
        .rename("weekday_mean")
        .reset_index()
        .merge(window_mean.reset_index(), on=keys, how="left")
    )
    profile_table["profile"] = (
        profile_table["weekday_mean"] - profile_table["window_mean"]
    )

    valid_work = valid_df[keys].copy()
    valid_work["weekday"] = pd.to_datetime(valid_df["date"]).dt.day_of_week.to_numpy()

    prediction_df = valid_work.merge(
        level_table.reset_index(), on=keys, how="left"
    ).merge(
        profile_table[keys + ["weekday", "profile"]],
        on=keys + ["weekday"],
        how="left",
    )

    log_prediction = (
        prediction_df["level"].to_numpy(dtype=float)
        + prediction_df["profile"].fillna(0.0).to_numpy(dtype=float)
    )
    baseline_prediction_arr = np.clip(np.expm1(log_prediction), 0.0, None)

    global_mean = train_df[target_col].mean()
    baseline_prediction_arr = np.where(
        np.isnan(baseline_prediction_arr), global_mean, baseline_prediction_arr
    )

    return baseline_prediction_arr.astype(float)


class BaselineModel(BaseModel):
    """Base adapter for baselines that learn from training history."""

    def __init__(self, target_col="sales", **params):
        self.target_col = target_col
        self.params = dict(params)
        self.train_df = None

    def fit(self, train_data, y=None, valid_data=None):
        self.train_df = (
            train_data.frame
            if isinstance(train_data, ModelDataset)
            else train_data
        )
        if self.train_df is None:
            raise ValueError("Baseline training data must include a source frame.")
        return self

    def predict(self, data):
        valid_df = data.frame if isinstance(data, ModelDataset) else data
        if self.train_df is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self._predict(self.train_df, valid_df)

    def get_params(self):
        return {"target_col": self.target_col, **self.params}

    def get_metadata(self):
        return {"model_family": "baseline"}

    def _predict(self, train_df, valid_df):
        raise NotImplementedError


class GlobalMeanBaseline(BaselineModel):
    def _predict(self, train_df, valid_df):
        return _predict_global_mean(train_df, valid_df, self.target_col)


class NaiveBaseline(BaselineModel):
    def _predict(self, train_df, valid_df):
        return _predict_naive(train_df, valid_df, self.target_col)


class LagBaseline(BaselineModel):
    def __init__(self, lag_days=None, **params):
        if lag_days is None:
            raise ValueError("lag_days is required for LagBaseline.")
        super().__init__(**params)
        self.lag_days = int(lag_days)

    def _predict(self, train_df, valid_df):
        return _predict_lag(
            train_df,
            valid_df,
            self.target_col,
            lag_days=self.lag_days,
        )

    def get_params(self):
        return {**super().get_params(), "lag_days": self.lag_days}


class SeasonalAverageBaseline(BaselineModel):
    def __init__(self, seasonal_window=4, **params):
        super().__init__(**params)
        self.seasonal_window = int(seasonal_window)

    def _predict(self, train_df, valid_df):
        predictions, _ = _predict_seasonal_average(
            train_df,
            valid_df,
            self.target_col,
            seasonal_window=self.seasonal_window,
        )
        return predictions

    def get_params(self):
        return {
            **super().get_params(),
            "seasonal_window": self.seasonal_window,
        }


class LogWeekdayProfileBaseline(BaselineModel):
    def _predict(self, train_df, valid_df):
        return _predict_log_weekday_profile(train_df, valid_df, self.target_col)


class StoreFamilyMeanBaseline(BaselineModel):
    def _predict(self, train_df, valid_df):
        predictions, _ = _predict_store_family_mean(
            train_df,
            valid_df,
            self.target_col,
        )
        return predictions

