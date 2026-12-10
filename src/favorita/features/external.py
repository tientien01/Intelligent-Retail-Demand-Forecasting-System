"""Leakage-safe joins for store, holiday, oil, and transaction data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .grid import daily_series, to_daily_grid

# holidays_events.csv types that mean "the day off was taken on this date".
HOLIDAY_TYPES = ("Holiday", "Transfer", "Bridge", "Additional")


def add_store_features(df: pd.DataFrame, stores_df: pd.DataFrame | None) -> pd.DataFrame:
    if stores_df is None:
        return df.copy()
    store_cols = [c for c in ["store_nbr", "city", "state", "type", "cluster"] if c in stores_df]
    stores = stores_df[store_cols].drop_duplicates("store_nbr")
    return df.merge(stores, on="store_nbr", how="left", validate="many_to_one")


def _locale_flag(keys: pd.DataFrame, rows: pd.DataFrame, locale: str, key: str | None) -> np.ndarray:
    """1 where a ``rows`` entry of ``locale`` applies to the (date, city, state) row."""

    events = rows.loc[rows["locale"] == locale]
    if events.empty:
        return np.zeros(len(keys), dtype="int8")
    if key is None:
        return keys["date"].isin(events["date"]).to_numpy().astype("int8")
    if key not in keys.columns:
        return np.zeros(len(keys), dtype="int8")
    lookup = pd.MultiIndex.from_frame(events[["date", "locale_name"]].drop_duplicates())
    mine = pd.MultiIndex.from_arrays([keys["date"], keys[key].astype(object)])
    return mine.isin(lookup).astype("int8")


def add_holiday_features(
    df: pd.DataFrame,
    holidays_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach holiday and event indicators for each row's date and store location.

    - ``transferred == True`` rows are dropped (the day was not celebrated);
      ``Work Day`` rows are ignored.
    - ``Holiday``, ``Transfer``, ``Bridge``, ``Additional`` count as holidays;
      ``Event`` rows set ``is_event`` only.
    - Regional holidays apply where the row's ``state`` equals ``locale_name``,
      local holidays where its ``city`` does.
    """

    data = df.copy()
    if holidays_df is None:
        return data

    holidays = holidays_df.copy()
    holidays["date"] = pd.to_datetime(holidays["date"])
    if "holiday_type" in holidays.columns and "type" not in holidays.columns:
        holidays = holidays.rename(columns={"holiday_type": "type"})
    if "transferred" in holidays.columns:
        transferred = holidays["transferred"].astype(str).str.lower().isin(["true", "1"])
        holidays = holidays.loc[~transferred]
    holidays = holidays.loc[holidays["type"] != "Work Day"]
    day_off = holidays.loc[holidays["type"].isin(HOLIDAY_TYPES)]
    events = holidays.loc[holidays["type"] == "Event"]

    data["date"] = pd.to_datetime(data["date"])
    key_cols = ["date"] + [c for c in ("city", "state") if c in data.columns]
    keys = data[key_cols].drop_duplicates().reset_index(drop=True)

    keys["is_national_holiday"] = _locale_flag(keys, day_off, "National", None)
    keys["is_regional_holiday"] = _locale_flag(keys, day_off, "Regional", "state")
    keys["is_local_holiday"] = _locale_flag(keys, day_off, "Local", "city")
    keys["is_holiday"] = (
        keys[["is_national_holiday", "is_regional_holiday", "is_local_holiday"]].max(axis=1)
    ).astype("int8")
    keys["is_event"] = np.maximum.reduce(
        [
            _locale_flag(keys, events, "National", None),
            _locale_flag(keys, events, "Regional", "state"),
            _locale_flag(keys, events, "Local", "city"),
        ]
    ).astype("int8")

    # Distance to the nearest holiday date of any locale (dates are known in advance).
    holiday_days = np.sort(day_off["date"].drop_duplicates().to_numpy().astype("datetime64[D]").astype("int64"))
    row_days = keys["date"].to_numpy().astype("datetime64[D]").astype("int64")
    if len(holiday_days):
        pos = np.searchsorted(holiday_days, row_days)
        after = holiday_days[np.clip(pos, 0, len(holiday_days) - 1)]
        before = holiday_days[np.clip(pos - 1, 0, len(holiday_days) - 1)]
        keys["days_to_holiday"] = np.minimum(np.abs(after - row_days), np.abs(row_days - before)).astype(
            "float32"
        )
    else:
        keys["days_to_holiday"] = np.float32(np.nan)

    data = data.merge(keys, on=key_cols, how="left", validate="many_to_one")
    if "onpromotion" in data.columns:
        data["holiday_x_onpromotion"] = data["is_holiday"] * data["onpromotion"]
    return data


def add_oil_features(
    df: pd.DataFrame,
    oil_df: pd.DataFrame | None,
    cutoff=None,
) -> pd.DataFrame:
    """Attach oil price features computed on a daily, forward-filled calendar.

    Oil is reindexed to every calendar day and forward-filled before any lag
    or rolling stat, so a Saturday gets Friday's price. With ``cutoff``,
    prices dated after ``cutoff`` are replaced by the last price on or before
    ``cutoff``. Forward fill only; backward fill would copy future prices
    into the past.
    """

    data = df.copy()
    if oil_df is None or "dcoilwtico" not in oil_df.columns:
        return data

    oil = oil_df[["date", "dcoilwtico"]].copy()
    oil["date"] = pd.to_datetime(oil["date"])
    if cutoff is not None:
        oil = oil.loc[oil["date"] <= pd.Timestamp(cutoff)]

    data["date"] = pd.to_datetime(data["date"])
    start = min(oil["date"].min(), data["date"].min()) if len(oil) else data["date"].min()
    end = max(oil["date"].max(), data["date"].max()) if len(oil) else data["date"].max()
    price = pd.Series(daily_series(oil, "dcoilwtico", start, end), index=pd.date_range(start, end, freq="D"))

    daily = pd.DataFrame({"date": price.index, "dcoilwtico": price.to_numpy()})
    daily["oil_lag_1"] = price.shift(1).to_numpy()
    daily["oil_lag_7"] = price.shift(7).to_numpy()
    daily["oil_change_1"] = price.diff().to_numpy()
    daily["oil_roll_mean_7"] = price.rolling(7, min_periods=1).mean().to_numpy()
    daily["oil_roll_mean_28"] = price.rolling(28, min_periods=1).mean().to_numpy()
    return data.merge(daily, on="date", how="left", validate="many_to_one")


def add_transaction_features(
    df: pd.DataFrame,
    transactions_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach historical store transactions, excluding same-day values.

    Lags and rolling windows count calendar days: each store is reindexed to
    a daily grid first, so a closed day is a missing day, not a skipped one.
    """

    data = df.copy()
    if transactions_df is None or "transactions" not in transactions_df.columns:
        return data

    transactions = transactions_df.groupby(["date", "store_nbr"], as_index=False)["transactions"].sum()
    transactions["date"] = pd.to_datetime(transactions["date"])
    data["date"] = pd.to_datetime(data["date"])
    end = max(transactions["date"].max(), data["date"].max())
    grid = to_daily_grid(transactions, keys=["store_nbr"], value_cols=["transactions"], end=end)
    grid = grid.sort_values(["store_nbr", "date"]).reset_index(drop=True)

    grouped = grid.groupby("store_nbr", sort=False)["transactions"]
    grid["transactions_lag_1"] = grouped.shift(1)
    grid["transactions_lag_7"] = grouped.shift(7)
    grid["transactions_roll_mean_7"] = grouped.transform(
        lambda values: values.shift(1).rolling(7, min_periods=1).mean()
    )
    keep = ["date", "store_nbr", "transactions_lag_1", "transactions_lag_7", "transactions_roll_mean_7"]
    return data.merge(grid[keep], on=["date", "store_nbr"], how="left", validate="many_to_one")
