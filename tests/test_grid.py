"""Daily grid helpers (SPEC R8 calendar-based lags; plan contract favorita.features.grid)."""

import numpy as np
import pandas as pd


def _series_with_gap() -> pd.DataFrame:
    dates = pd.to_datetime(["2016-12-23", "2016-12-24", "2016-12-26", "2016-12-27"])
    return pd.DataFrame(
        {
            "date": dates,
            "store_nbr": [1, 1, 1, 1],
            "family": ["GROCERY I"] * 4,
            "sales": [10.0, 11.0, 12.0, 13.0],
            "onpromotion": [0, 1, 0, 1],
        }
    )


# SPEC R8: reindex each series to a full daily grid (train.csv has no Dec 25)
def test_to_daily_grid_inserts_missing_date_as_nan():
    from favorita.features.grid import to_daily_grid

    df = _series_with_gap()
    original = df.copy()

    grid = to_daily_grid(df, keys=["store_nbr", "family"], value_cols=["sales"])

    assert list(grid["date"].sort_values()) == list(
        pd.date_range("2016-12-23", "2016-12-27", freq="D")
    )
    christmas = grid.loc[grid["date"] == pd.Timestamp("2016-12-25")]
    assert len(christmas) == 1
    assert np.isnan(christmas["sales"].iloc[0])
    kept = grid.loc[grid["date"] == pd.Timestamp("2016-12-26"), "sales"]
    assert kept.iloc[0] == 12.0
    pd.testing.assert_frame_equal(df, original)


# Plan contract: mask_after sets only `cols` to NaN, only after cutoff, input unchanged
def test_mask_after_sets_only_given_cols_after_cutoff():
    from favorita.features.grid import mask_after

    df = _series_with_gap()
    original = df.copy()
    cutoff = pd.Timestamp("2016-12-24")

    masked = mask_after(df, cutoff, cols=["sales"])

    after = masked["date"] > cutoff
    assert masked.loc[after, "sales"].isna().all()
    assert masked.loc[~after, "sales"].tolist() == [10.0, 11.0]
    assert masked["onpromotion"].tolist() == original["onpromotion"].tolist()
    assert masked["date"].tolist() == original["date"].tolist()
    pd.testing.assert_frame_equal(df, original)
