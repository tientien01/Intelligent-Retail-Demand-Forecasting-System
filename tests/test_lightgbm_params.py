"""LightGBM row subsampling needs a frequency, or LightGBM silently ignores it (SPEC R7)."""

import pytest

from favorita.models.tree_based import LightGBMModel


@pytest.mark.parametrize(
    "params",
    [
        {"subsample": 0.8},
        {"bagging_fraction": 0.7},
        {"subsample": 0.8, "subsample_freq": 0},
    ],
)
def test_row_subsampling_without_frequency_is_rejected(params):
    with pytest.raises(ValueError, match="subsample_freq"):
        LightGBMModel(**params)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"subsample": 1.0},
        {"subsample": 0.8, "subsample_freq": 1},
        {"bagging_fraction": 0.7, "bagging_freq": 1},
    ],
)
def test_valid_subsampling_settings_are_accepted(params):
    LightGBMModel(**params)
