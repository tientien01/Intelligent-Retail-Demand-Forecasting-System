"""Phase 2-3 acceptance tests: earthquake-in-history flag.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 7. quake_in_history_56 =
1 when the 56 days ending at the row's cutoff overlap 2016-04-16..2016-04-30.
"""

import numpy as np
import pandas as pd
from conftest import FAMILIES, STORES

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

QUAKE_START, QUAKE_END = pd.Timestamp("2016-04-16"), pd.Timestamp("2016-04-30")


def _sales_2016() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2016-01-01", "2016-08-16", freq="D")
    sales = pd.MultiIndex.from_product(
        [dates, STORES, FAMILIES], names=["date", "store_nbr", "family"]
    ).to_frame(index=False)
    sales["sales"] = np.round(rng.uniform(0, 200, len(sales)), 2)
    sales["onpromotion"] = rng.integers(0, 5, len(sales)).astype(int)
    sales["store_nbr"] = sales["store_nbr"].astype(int)
    sales["family"] = sales["family"].astype(str)
    return sales


def _expected(cutoff: pd.Timestamp) -> int:
    start = cutoff - pd.Timedelta(days=55)
    return int(start <= QUAKE_END and cutoff >= QUAKE_START)


def _build(sales, quake: bool):
    from favorita.features.options import FeatureOptions
    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    return build_fold_dataset(
        sales,
        fold,
        design="direct",
        n_cutoffs=16,  # cutoffs 2016-03-27 .. 2016-07-10, weekly
        step_days=7,
        horizon=HORIZON,
        options=FeatureOptions(quake=quake),
    )


# Contract 7: the flag follows the overlap rule on every row; present only when enabled
def test_quake_in_history_56():
    sales = _sales_2016()
    _, _, cols_off = _build(sales, quake=False)
    train, valid, cols = _build(sales, quake=True)

    assert "quake_in_history_56" not in cols_off
    assert "quake_in_history_56" in cols
    for frame in (train, valid):
        expected = frame["cutoff"].map(lambda c: _expected(pd.Timestamp(c))).to_numpy()
        np.testing.assert_array_equal(frame["quake_in_history_56"].to_numpy(dtype=int), expected)
    flags = set(train["quake_in_history_56"].astype(int))
    assert flags == {0, 1}, "training cutoffs should cover both sides of the quake window"
    assert (valid["quake_in_history_56"].astype(int) == 0).all()  # cutoff 2016-07-31
