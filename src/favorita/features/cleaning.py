"""Known data errors in train.csv, corrected without reading the future."""

from __future__ import annotations

import pandas as pd

# (store_nbr, family, date): single-day spikes that are data errors, not demand.
# Store 39 MEATS sold ~89,000 on 2016-10-07 (the series normally sells a few hundred).
KNOWN_OUTLIERS: tuple[tuple[int, str, str], ...] = ((39, "MEATS", "2016-10-07"),)
CAP_WINDOW_DAYS = 56


def cap_known_outliers(df: pd.DataFrame, train_end) -> pd.DataFrame:
    """Replace each known outlier's sales by the max of its series over the previous 56 days.

    Only outliers dated on or before ``train_end`` are touched (so the cap
    never reads or changes data after the cutoff); a missing row is a no-op.
    Returns a copy; ``df`` is not mutated.
    """

    train_end = pd.Timestamp(train_end)
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    for store, family, day in KNOWN_OUTLIERS:
        day = pd.Timestamp(day)
        if day > train_end:
            continue
        series = (out["store_nbr"].astype("int64") == store) & (out["family"].astype(str) == family)
        target = series & (dates == day)
        if not target.any():
            continue
        window = series & (dates >= day - pd.Timedelta(days=CAP_WINDOW_DAYS)) & (dates < day)
        cap = out.loc[window, "sales"].max()
        if pd.isna(cap):
            continue
        out.loc[target, "sales"] = cap
    return out
