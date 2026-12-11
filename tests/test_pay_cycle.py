"""Phase 2-3 acceptance tests: pay-cycle calendar features.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 4. Paydays are the 15th
and the last day of each month.
"""

import pandas as pd
import pytest

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

PAY_COLUMNS = ["days_since_payday", "days_to_payday"]


def _pay(dates):
    from favorita.features.calendar import add_pay_cycle_features

    frame = pd.DataFrame({"date": pd.to_datetime(dates)})
    return add_pay_cycle_features(frame)


def _reference(date: pd.Timestamp) -> tuple[int, int]:
    def is_payday(day):
        return day.day == 15 or day.is_month_end

    since = next(k for k in range(0, 40) if is_payday(date - pd.Timedelta(days=k)))
    to = next(k for k in range(0, 40) if is_payday(date + pd.Timedelta(days=k)))
    return since, to


# Contract 4: the worked examples
@pytest.mark.parametrize(
    "date, since, to",
    [
        ("2016-02-10", 10, 5),
        ("2016-02-29", 0, 0),
        ("2016-03-01", 1, 14),
        ("2017-08-16", 1, 15),
        ("2016-02-15", 0, 0),
        ("2016-02-16", 1, 13),
    ],
)
def test_pay_cycle_examples(date, since, to):
    out = _pay([date])
    assert int(out["days_since_payday"].iloc[0]) == since
    assert int(out["days_to_payday"].iloc[0]) == to


# Contract 4: every day of two years matches the definition (month ends of 28..31 days)
def test_pay_cycle_matches_definition_over_two_years():
    dates = pd.date_range("2015-12-01", "2017-12-31", freq="D")
    out = _pay(dates)
    assert len(out) == len(dates)
    for date, since, to in zip(out["date"], out["days_since_payday"], out["days_to_payday"]):
        assert (int(since), int(to)) == _reference(pd.Timestamp(date)), date


# Contract 4: the input frame is kept (other columns, row order) and gains the two columns
def test_pay_cycle_keeps_input_columns():
    from favorita.features.calendar import add_pay_cycle_features

    frame = pd.DataFrame({"date": pd.to_datetime(["2016-03-01", "2016-02-10"]), "x": [1, 2]})
    out = add_pay_cycle_features(frame)
    assert list(out["x"]) == [1, 2]
    assert set(PAY_COLUMNS) <= set(out.columns)
    assert list(frame.columns) == ["date", "x"], "input frame mutated"


# Contract 4: options.pay_cycle adds the columns to both frames and to the feature columns
def test_build_fold_dataset_pay_cycle_option(data):
    from favorita.features.options import FeatureOptions
    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(data.sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    kwargs = dict(design="direct", n_cutoffs=4, step_days=7, horizon=HORIZON, stores_df=data.stores)
    _, _, cols_off = build_fold_dataset(data.sales, fold, **kwargs)
    train, valid, cols = build_fold_dataset(data.sales, fold, options=FeatureOptions(pay_cycle=True), **kwargs)

    assert not set(PAY_COLUMNS) & set(cols_off)
    assert set(PAY_COLUMNS) <= set(cols)
    for frame in (train, valid):
        for date, since, to in zip(frame["date"], frame["days_since_payday"], frame["days_to_payday"]):
            assert (int(since), int(to)) == _reference(pd.Timestamp(date))
