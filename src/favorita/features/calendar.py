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
