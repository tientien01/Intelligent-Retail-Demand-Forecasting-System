"""Calendar features that are known at forecast time."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(
    df: pd.DataFrame,
    date_col: str = "date",
) -> pd.DataFrame:
    """Add reusable calendar and cyclical calendar features."""

    if date_col not in df.columns:
        raise KeyError(f"Missing date column: {date_col}")

    data = df.copy()
    date = pd.to_datetime(data[date_col])

    data["year"] = date.dt.year.astype("int16")
    data["month"] = date.dt.month.astype("int8")
    data["day"] = date.dt.day.astype("int8")
    data["dayofweek"] = date.dt.day_of_week.astype("int8")
    data["dayofyear"] = date.dt.day_of_year.astype("int16")
    data["weekofyear"] = date.dt.isocalendar().week.astype("int16")
    data["is_weekend"] = (data["dayofweek"] >= 5).astype("int8")
    # Public-sector wages are paid on the 15th and on the last day of the month.
    data["is_payday"] = ((date.dt.day == 15) | date.dt.is_month_end).astype("int8")

    data["sin_dayofweek"] = np.sin(2 * np.pi * data["dayofweek"] / 7)
    data["cos_dayofweek"] = np.cos(2 * np.pi * data["dayofweek"] / 7)
    data["sin_month"] = np.sin(2 * np.pi * (data["month"] - 1) / 12)
    data["cos_month"] = np.cos(2 * np.pi * (data["month"] - 1) / 12)
    data["sin_dayofyear"] = np.sin(2 * np.pi * (data["dayofyear"] - 1) / 365.25)
    data["cos_dayofyear"] = np.cos(2 * np.pi * (data["dayofyear"] - 1) / 365.25)
    return data


def add_pay_cycle_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add the position in the public-sector pay cycle (paydays: the 15th and the month end).

    - ``days_since_payday``: days since the latest payday on or before the date
      (0 on a payday);
    - ``days_to_payday``: days until the next payday on or after the date
      (0 on a payday).

    Known in advance (calendar only). Returns a copy.
    """

    if date_col not in df.columns:
        raise KeyError(f"Missing date column: {date_col}")
    data = df.copy()
    date = pd.to_datetime(data[date_col])
    day = date.dt.day.to_numpy()
    days_in_month = date.dt.days_in_month.to_numpy()
    month_end = day == days_in_month
    # Before the 15th the latest payday is the previous month end, ``day`` days ago.
    since = np.where(day < 15, day, np.where(month_end, 0, day - 15))
    to = np.where(day <= 15, 15 - day, days_in_month - day)
    data["days_since_payday"] = since.astype("int8")
    data["days_to_payday"] = to.astype("int8")
    return data
