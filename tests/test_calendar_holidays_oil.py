"""Domain-correct features on toy frames (SPEC R8)."""

import re

import numpy as np
import pandas as pd
import pytest

from favorita.features.calendar import add_calendar_features
from favorita.features.external import (
    add_holiday_features,
    add_oil_features,
    add_transaction_features,
)


# ---------------------------------------------------------------- payday

PAYDAY_CASES = [
    ("2017-01-15", 1),  # 15th
    ("2017-01-31", 1),  # last day, 31-day month
    ("2017-04-30", 1),  # last day, 30-day month
    ("2017-04-29", 0),
    ("2017-02-28", 1),  # February, non-leap year
    ("2016-02-29", 1),  # February, leap year
    ("2016-02-28", 0),
    ("2017-03-30", 0),
    ("2017-03-31", 1),
    ("2017-03-16", 0),
]


# SPEC R8: payday on the 15th and the last day of every month (30-day months, February)
@pytest.mark.parametrize("date, expected", PAYDAY_CASES)
def test_payday_is_15th_and_last_day_of_month(date, expected):
    df = pd.DataFrame(
        {
            "date": pd.to_datetime([date]),
            "store_nbr": [1],
            "family": ["GROCERY I"],
            "sales": [1.0],
            "onpromotion": [0],
        }
    )
    out = add_calendar_features(df)
    assert int(out["is_payday"].iloc[0]) == expected


# ---------------------------------------------------------------- holidays


def _holiday_panel() -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", "2017-01-31", freq="D")
    panel = pd.MultiIndex.from_product([dates, [1, 2]], names=["date", "store_nbr"]).to_frame(
        index=False
    )
    panel["family"] = "GROCERY I"
    panel["onpromotion"] = 1
    panel["city"] = panel["store_nbr"].map({1: "Quito", 2: "Guayaquil"})
    panel["state"] = panel["store_nbr"].map({1: "Pichincha", 2: "Guayas"})
    return panel


def _holidays() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-10", "2017-01-12", "2017-01-14", "2017-01-16"]),
            "type": ["Holiday", "Transfer", "Event", "Holiday"],
            "locale": ["National", "National", "National", "Regional"],
            "locale_name": ["Ecuador", "Ecuador", "Ecuador", "Pichincha"],
            "description": ["Moved holiday", "Traslado Moved holiday", "Some event", "Prov. day"],
            "transferred": [True, False, False, False],
        }
    )


def _value(out: pd.DataFrame, date: str, store: int, col: str) -> int:
    row = out.loc[(out["date"] == pd.Timestamp(date)) & (out["store_nbr"] == store), col]
    assert len(row) == 1, f"expected one row for {date}, store {store}"
    return int(row.iloc[0])


# SPEC R8: a transferred holiday (transferred == True) was not celebrated on that date
def test_transferred_holiday_is_not_a_holiday():
    out = add_holiday_features(_holiday_panel(), _holidays())
    assert _value(out, "2017-01-10", 1, "is_holiday") == 0
    assert _value(out, "2017-01-10", 2, "is_holiday") == 0


# SPEC R8: Transfer rows (the day it was actually celebrated) count as holidays
def test_transfer_row_counts_as_holiday():
    out = add_holiday_features(_holiday_panel(), _holidays())
    assert _value(out, "2017-01-12", 1, "is_holiday") == 1
    assert _value(out, "2017-01-12", 2, "is_holiday") == 1


# SPEC R8: Events are treated separately from holidays
def test_event_sets_is_event_not_is_holiday():
    out = add_holiday_features(_holiday_panel(), _holidays())
    assert _value(out, "2017-01-14", 1, "is_event") == 1
    assert _value(out, "2017-01-14", 1, "is_holiday") == 0
    assert _value(out, "2017-01-13", 1, "is_event") == 0


# SPEC R8: regional holidays apply only to stores in that state
def test_regional_holiday_applies_only_to_stores_in_that_state():
    out = add_holiday_features(_holiday_panel(), _holidays())
    assert _value(out, "2017-01-16", 1, "is_regional_holiday") == 1
    assert _value(out, "2017-01-16", 1, "is_holiday") == 1
    assert _value(out, "2017-01-16", 2, "is_regional_holiday") == 0
    assert _value(out, "2017-01-16", 2, "is_holiday") == 0


# ---------------------------------------------------------------- oil


def _oil_panel() -> pd.DataFrame:
    dates = pd.date_range("2017-01-02", "2017-01-29", freq="D")  # Monday .. Sunday
    return pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "GROCERY I",
            "sales": 1.0,
            "onpromotion": 0,
        }
    )


def _oil() -> pd.DataFrame:
    dates = pd.date_range("2016-12-01", "2017-01-29", freq="D")
    weekdays = dates[dates.day_of_week < 5]
    return pd.DataFrame({"date": weekdays, "dcoilwtico": 40.0 + np.arange(len(weekdays))})


def _oil_at(out: pd.DataFrame, date: str, col: str = "dcoilwtico") -> float:
    return float(out.loc[out["date"] == pd.Timestamp(date), col].iloc[0])


def _price(oil: pd.DataFrame, date: str) -> float:
    return float(oil.loc[oil["date"] == pd.Timestamp(date), "dcoilwtico"].iloc[0])


# SPEC R8: oil reindexed daily and forward-filled, so a weekend gets Friday's price
def test_oil_weekend_uses_friday_price():
    oil = _oil()
    out = add_oil_features(_oil_panel(), oil)
    friday = _price(oil, "2017-01-06")
    assert _oil_at(out, "2017-01-07") == pytest.approx(friday)  # Saturday
    assert _oil_at(out, "2017-01-08") == pytest.approx(friday)  # Sunday
    # Lags count calendar days on the filled series: Sunday's lag 1 is Saturday = Friday's price.
    assert _oil_at(out, "2017-01-08", "oil_lag_1") == pytest.approx(friday)


# Plan decision Q2 (user): oil after the cutoff is replaced by the last price known at the cutoff
def test_oil_after_cutoff_is_last_known_price():
    oil = _oil()
    cutoff = pd.Timestamp("2017-01-18")  # Wednesday
    out = add_oil_features(_oil_panel(), oil, cutoff=cutoff)
    last_known = _price(oil, "2017-01-18")
    after = out.loc[out["date"] > cutoff, "dcoilwtico"]
    assert len(after) > 0
    assert np.allclose(after.to_numpy(dtype=float), last_known)
    assert _oil_at(out, "2017-01-17") == pytest.approx(_price(oil, "2017-01-17"))


# ---------------------------------------------------------------- transactions


# SPEC R8: transaction lags count calendar days; a closed store day is missing, not skipped
def test_transaction_lags_count_calendar_days_over_closed_day():
    dates = pd.date_range("2017-01-01", "2017-02-28", freq="D")
    panel = pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "GROCERY I",
            "sales": 1.0,
            "onpromotion": 0,
        }
    )
    closed = pd.Timestamp("2017-01-20")
    open_days = dates[dates != closed]
    transactions = pd.DataFrame(
        {
            "date": open_days,
            "store_nbr": 1,
            "transactions": 1000.0 + np.arange(len(open_days)),
        }
    )
    by_date = transactions.set_index("date")["transactions"]

    out = add_transaction_features(panel, transactions)

    lag_cols = [c for c in out.columns if re.fullmatch(r"transactions_lag_\d+", c)]
    assert lag_cols, "no transactions_lag_<k> columns were built"
    checked = 0
    for col in lag_cols:
        k = int(col.rsplit("_", 1)[1])
        for _, row in out.iterrows():
            source = row["date"] - pd.Timedelta(days=k)
            if source in by_date.index and row["date"] > closed:
                assert row[col] == pytest.approx(by_date[source]), (
                    f"{col} on {row['date'].date()} should be transactions on {source.date()}"
                )
                checked += 1
    assert checked > 0
