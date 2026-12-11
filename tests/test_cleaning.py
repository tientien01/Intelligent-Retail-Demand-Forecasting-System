"""Phase 2-3 acceptance tests: known-outlier cap.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 6. (store 39, MEATS,
2016-10-07) sales become the max of that series over the previous 56 days,
only when the date <= train_end; the input is not mutated.
"""

import numpy as np
import pandas as pd

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

OUTLIER_DATE = pd.Timestamp("2016-10-07")
WINDOW_MAX = 500.0  # 2016-09-01, inside the previous 56 days
OLD_PEAK = 900.0  # 2016-08-01, 67 days before: outside the window


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    dates = pd.date_range("2016-07-01", "2016-10-31", freq="D")
    rows = []
    for store, family in [(39, "MEATS"), (39, "GROCERY I"), (40, "MEATS")]:
        for date in dates:
            rows.append((date, store, family, float(np.round(rng.uniform(50, 200), 2)), 0))
    frame = pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales", "onpromotion"])
    meats39 = (frame["store_nbr"] == 39) & (frame["family"] == "MEATS")
    frame.loc[meats39 & (frame["date"] == pd.Timestamp("2016-09-01")), "sales"] = WINDOW_MAX
    frame.loc[meats39 & (frame["date"] == pd.Timestamp("2016-08-01")), "sales"] = OLD_PEAK
    frame.loc[meats39 & (frame["date"] == OUTLIER_DATE), "sales"] = 89_000.0
    # Same date, other series: big values that must stay.
    frame.loc[~meats39 & (frame["date"] == OUTLIER_DATE), "sales"] = 77_000.0
    return frame.sample(frac=1.0, random_state=1).reset_index(drop=True)


def _sorted(frame):
    return frame.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)


def _is_outlier(frame):
    return (
        (frame["store_nbr"] == 39) & (frame["family"] == "MEATS") & (frame["date"] == OUTLIER_DATE)
    )


# Contract 6: the outlier becomes the max of the previous 56 days; nothing else changes; input not mutated
def test_cap_known_outliers_replaces_outlier_only():
    from favorita.features.cleaning import cap_known_outliers

    frame = _panel()
    before = frame.copy()
    out = cap_known_outliers(frame, pd.Timestamp("2016-10-31"))

    pd.testing.assert_frame_equal(frame, before)
    assert len(out) == len(frame)
    target = _is_outlier(out)
    assert target.sum() == 1
    assert out.loc[target, "sales"].iloc[0] == WINDOW_MAX
    others_out = out.loc[~target].sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    others_in = frame.loc[~_is_outlier(frame)].sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(others_out, others_in)


# Contract 6: no-op when the date is after train_end
def test_cap_known_outliers_noop_after_train_end():
    from favorita.features.cleaning import cap_known_outliers

    frame = _panel()
    out = cap_known_outliers(frame, pd.Timestamp("2016-10-06"))
    pd.testing.assert_frame_equal(_sorted(out), _sorted(frame))


# Contract 6: no-op when the row is absent
def test_cap_known_outliers_noop_when_absent():
    from favorita.features.cleaning import cap_known_outliers

    frame = _panel()
    frame = frame.loc[~_is_outlier(frame)].reset_index(drop=True)
    out = cap_known_outliers(frame, pd.Timestamp("2016-10-31"))
    pd.testing.assert_frame_equal(_sorted(out), _sorted(frame))


# Contract 6: options.clean_outliers on a panel without the outlier gives the default frames
def test_clean_outliers_option_noop_without_outlier(data):
    from favorita.features.options import FeatureOptions
    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(data.sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    kwargs = dict(design="direct", n_cutoffs=4, step_days=7, horizon=HORIZON, stores_df=data.stores)
    train_a, valid_a, cols_a = build_fold_dataset(data.sales, fold, **kwargs)
    train_b, valid_b, cols_b = build_fold_dataset(
        data.sales, fold, options=FeatureOptions(clean_outliers=True), **kwargs
    )
    assert cols_a == cols_b
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(valid_a, valid_b)
