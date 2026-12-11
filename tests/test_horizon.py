"""The product horizon is the 16 days of the Kaggle test set (2017-08-16..2017-08-31).

One value, ``favorita.config.HORIZON``, drives every module-level HORIZON and
every default ``horizon`` parameter; training cutoffs sit a whole number of
weeks before ``train_end`` so they share its weekday.
"""

import importlib
import inspect
import math

import pandas as pd
import pytest

KAGGLE_TEST_DAYS = len(pd.date_range("2017-08-16", "2017-08-31", freq="D"))


def test_config_horizon_is_the_kaggle_test_length():
    from favorita import config

    assert KAGGLE_TEST_DAYS == 16
    assert config.HORIZON == KAGGLE_TEST_DAYS


@pytest.mark.parametrize(
    "module_name",
    [
        "favorita.serving",
        "favorita.experiments.r1_designs",
        "favorita.experiments.r3_results",
        "favorita.experiments.r4_ablation",
    ],
)
def test_module_horizon_equals_config(module_name):
    from favorita import config

    module = importlib.import_module(module_name)
    assert module.HORIZON == config.HORIZON == 16, f"{module_name}.HORIZON"


@pytest.mark.parametrize(
    "module_name, function_name",
    [
        ("favorita.features.direct", "training_cutoffs"),
        ("favorita.features.direct", "_build_direct"),
        ("favorita.features.direct", "build_asof_features"),
        ("favorita.features.presets", "build_fold_features"),
        ("favorita.features.presets", "build_fold_dataset"),
    ],
)
def test_default_horizon_parameter_equals_config(module_name, function_name):
    from favorita import config

    function = getattr(importlib.import_module(module_name), function_name)
    default = inspect.signature(function).parameters["horizon"].default
    assert default == config.HORIZON == 16, f"{module_name}.{function_name}(horizon={default})"


@pytest.mark.parametrize(
    "horizon, train_end, expected_offset_days",
    [
        (16, "2017-08-15", 21),
        (16, "2017-07-31", 21),
        (15, "2017-08-15", 21),
        (7, "2017-08-15", 7),
        (14, "2017-06-03", 14),
        (1, "2017-06-03", 7),
    ],
)
def test_training_cutoffs_last_is_whole_weeks_before_train_end(horizon, train_end, expected_offset_days):
    from favorita.features.direct import training_cutoffs

    train_end = pd.Timestamp(train_end)
    assert expected_offset_days == 7 * math.ceil(horizon / 7)

    stamps = [pd.Timestamp(c) for c in training_cutoffs(train_end, n_cutoffs=6, step_days=7, horizon=horizon)]

    assert len(stamps) == 6
    assert stamps == sorted(stamps)
    assert all((b - a).days == 7 for a, b in zip(stamps, stamps[1:]))
    assert stamps[-1] == train_end - pd.Timedelta(days=expected_offset_days)
    assert all(c.day_of_week == train_end.day_of_week for c in stamps)
    assert all(c + pd.Timedelta(days=horizon) <= train_end for c in stamps)
