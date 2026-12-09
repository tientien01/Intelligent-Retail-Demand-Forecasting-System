"""Leakage-safe joins for store, holiday, oil, and transaction data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_store_features(df: pd.DataFrame, stores_df: pd.DataFrame | None) -> pd.DataFrame:
    if stores_df is None:
        return df.copy()
    store_cols = [c for c in ["store_nbr", "city", "state", "type", "cluster"] if c in stores_df]
    stores = stores_df[store_cols].drop_duplicates("store_nbr")
    return df.merge(stores, on="store_nbr", how="left", validate="many_to_one")


def add_holiday_features(
    df: pd.DataFrame,
    holidays_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach national, regional, and local holiday indicators."""

    data = df.copy()
    if holidays_df is None:
        return data

    holidays = holidays_df.copy()
    holidays["date"] = pd.to_datetime(holidays["date"])
    holiday_type_column = "type" if "type" in holidays.columns else "holiday_type"
    if holiday_type_column in holidays.columns:
        holidays = holidays[holidays[holiday_type_column] != "Work Day"].copy()
    if holidays.empty:
        return data

    holidays = holidays.rename(columns={holiday_type_column: "holiday_type"})
    event_dates = holidays[["date"]].drop_duplicates()
    data = data.merge(
        event_dates.assign(is_holiday=1),
        on="date",
        how="left",
        validate="many_to_one",
    )
    data["is_holiday"] = data["is_holiday"].fillna(0).astype("int8")

    for locale, key in [("National", None), ("Regional", "state"), ("Local", "city")]:
        events = holidays[holidays["locale"] == locale].copy()
        if key is None:
            events = events[["date"]].drop_duplicates().assign(**{f"is_{locale.lower()}_holiday": 1})
            data = data.merge(events, on="date", how="left", validate="many_to_one")
        elif key in data.columns and "locale_name" in events.columns:
            events = events[["date", "locale_name"]].drop_duplicates()
            events[f"is_{locale.lower()}_holiday"] = 1
            data = data.merge(
                events,
                left_on=["date", key],
                right_on=["date", "locale_name"],
                how="left",
                validate="many_to_one",
            ).drop(columns="locale_name")
        column = f"is_{locale.lower()}_holiday"
        if column not in data.columns:
            data[column] = 0
        data[column] = data[column].fillna(0).astype("int8")

    data["holiday_x_onpromotion"] = data["is_holiday"] * data["onpromotion"]

    holiday_dates = np.sort(holidays["date"].drop_duplicates().to_numpy())
    unique_dates = pd.DataFrame({"date": data["date"].drop_duplicates()})
    unique_dates["days_to_holiday"] = unique_dates["date"].map(
        lambda value: int(np.min(np.abs(holiday_dates - np.datetime64(value)).astype("timedelta64[D]").astype(int)))
    )
    return data.merge(unique_dates, on="date", how="left", validate="many_to_one")


def add_oil_features(df: pd.DataFrame, oil_df: pd.DataFrame | None) -> pd.DataFrame:
    """Create oil features before joining them to the panel.

    The current oil value is allowed because Favorita provides ``dcoilwtico``
    for the test dates. Forward fill only uses earlier observations; backward
    fill is deliberately avoided because it would copy future values into the
    past.
    """

    data = df.copy()
    if oil_df is None or "dcoilwtico" not in oil_df.columns:
        return data

    oil = oil_df[["date", "dcoilwtico"]].copy()
    oil["date"] = pd.to_datetime(oil["date"])
    oil = oil.drop_duplicates("date").sort_values("date")
    # Forward fill uses only information from earlier dates. Do not use bfill:
    # it would copy a future oil value into an earlier missing date.
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill()
    oil["oil_lag_1"] = oil["dcoilwtico"].shift(1)
    oil["oil_lag_7"] = oil["dcoilwtico"].shift(7)
    oil["oil_change_1"] = oil["dcoilwtico"].diff()
    oil["oil_roll_mean_7"] = oil["dcoilwtico"].rolling(7, min_periods=1).mean()
    oil["oil_roll_mean_28"] = oil["dcoilwtico"].rolling(28, min_periods=1).mean()

    safe_columns = [
        "date",
        "dcoilwtico",
        "oil_lag_1",
        "oil_lag_7",
        "oil_change_1",
        "oil_roll_mean_7",
        "oil_roll_mean_28",
    ]
    return data.merge(oil[safe_columns], on="date", how="left", validate="many_to_one")


def add_transaction_features(
    df: pd.DataFrame,
    transactions_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach historical transaction features, excluding same-day values."""

    data = df.copy()
    if transactions_df is None or "transactions" not in transactions_df.columns:
        return data

    transactions = (
        transactions_df.groupby(["date", "store_nbr"], as_index=False)["transactions"]
        .sum()
        .sort_values(["store_nbr", "date"])
    )
    grouped = transactions.groupby("store_nbr", sort=False)["transactions"]
    transactions["transactions_lag_1"] = grouped.shift(1)
    transactions["transactions_lag_7"] = grouped.shift(7)
    transactions["transactions_roll_mean_7"] = grouped.transform(
        lambda values: values.shift(1).rolling(7, min_periods=1).mean()
    )
    keep = ["date", "store_nbr", "transactions_lag_1", "transactions_lag_7", "transactions_roll_mean_7"]
    return data.merge(transactions[keep], on=["date", "store_nbr"], how="left", validate="many_to_one")
