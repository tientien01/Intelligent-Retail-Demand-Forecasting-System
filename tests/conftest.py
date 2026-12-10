"""Shared synthetic data for the R1/R8 acceptance tests.

Small, deterministic frames shaped like the Kaggle CSVs, so every test runs
in well under a second.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

N_DAYS = 120
START = "2017-01-01"
STORES = [1, 2]
FAMILIES = ["GROCERY I", "PRODUCE"]


@dataclass
class SyntheticData:
    sales: pd.DataFrame
    transactions: pd.DataFrame
    oil: pd.DataFrame
    stores: pd.DataFrame
    holidays: pd.DataFrame


def make_synthetic_data(seed: int = 42) -> SyntheticData:
    """2 stores x 2 families x 120 days, plus transactions, oil, stores, holidays."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=N_DAYS, freq="D")

    index = pd.MultiIndex.from_product(
        [dates, STORES, FAMILIES], names=["date", "store_nbr", "family"]
    )
    sales = index.to_frame(index=False)
    weekly = 1.0 + 0.3 * np.sin(2 * np.pi * sales["date"].dt.day_of_week / 7)
    sales["sales"] = (
        np.round(100 * weekly + rng.normal(0, 10, len(sales)), 2).clip(lower=0).astype(float)
    )
    sales.loc[rng.random(len(sales)) < 0.1, "sales"] = 0.0
    sales["onpromotion"] = rng.integers(0, 5, len(sales)).astype(int)
    sales["store_nbr"] = sales["store_nbr"].astype(int)
    sales["family"] = sales["family"].astype(str)

    transactions = pd.MultiIndex.from_product(
        [dates, STORES], names=["date", "store_nbr"]
    ).to_frame(index=False)
    transactions["transactions"] = rng.integers(500, 1500, len(transactions)).astype(float)

    # Oil: weekday prices only, weekends missing (as in oil.csv).
    weekdays = dates[dates.day_of_week < 5]
    oil = pd.DataFrame(
        {"date": weekdays, "dcoilwtico": np.round(50 + rng.normal(0, 2, len(weekdays)), 2)}
    )

    stores = pd.DataFrame(
        {
            "store_nbr": STORES,
            "city": ["Quito", "Guayaquil"],
            "state": ["Pichincha", "Guayas"],
            "type": ["D", "A"],
            "cluster": [13, 6],
        }
    )

    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-02-27", "2017-04-14"]),
            "type": ["Holiday", "Holiday", "Holiday"],
            "locale": ["National", "National", "National"],
            "locale_name": ["Ecuador", "Ecuador", "Ecuador"],
            "description": ["Primer dia del ano", "Carnaval", "Viernes Santo"],
            "transferred": [False, False, False],
        }
    )
    return SyntheticData(sales, transactions, oil, stores, holidays)


@pytest.fixture
def data() -> SyntheticData:
    return make_synthetic_data()


SORT_COLS = ["date", "store_nbr", "family"]


def changed_columns(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    """Columns whose values differ between two row-aligned frames (NaN == NaN)."""

    changed = []
    for column in before.columns:
        left, right = before[column], after[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            same = np.isclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                rtol=1e-9,
                atol=0.0,
                equal_nan=True,
            )
        else:
            same = (left == right) | (left.isna() & right.isna())
        if not bool(np.all(same)):
            changed.append(column)
    return changed


def align(before: pd.DataFrame, after: pd.DataFrame, keys: list[str]):
    """Align two frames on ``keys`` and return them with identical row order."""

    assert not before.duplicated(keys).any(), f"duplicate rows on {keys}"
    assert not after.duplicated(keys).any(), f"duplicate rows on {keys}"
    left = before.sort_values(keys).reset_index(drop=True)
    right = after.sort_values(keys).reset_index(drop=True)
    assert left[keys].equals(right[keys]), "row sets differ between the two builds"
    assert list(left.columns) == list(right.columns), "column sets differ between the two builds"
    return left, right


def perturb_after(df: pd.DataFrame, cutoff, col: str) -> pd.DataFrame:
    out = df.copy()
    mask = out["date"] > cutoff
    out.loc[mask, col] = out.loc[mask, col] * 10 + 7
    return out


def mask_after_nan(df: pd.DataFrame, cutoff, col: str) -> pd.DataFrame:
    out = df.copy()
    out.loc[out["date"] > cutoff, col] = np.nan
    return out
