"""Tabular model adapters implementing the shared forecasting contract.

Every adapter fits on ``log1p(sales)`` and predicts ``expm1`` by default
(``log_target=True``), so all models optimise the same RMSLE-shaped loss.
"""

from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from .contracts import BaseModel, unpack_model_dataset

# Reproducible LightGBM runs: same seed and thread count give the same model.
LIGHTGBM_DEFAULTS = {"deterministic": True, "force_row_wise": True}


def _check_row_subsampling(params: dict[str, Any]) -> None:
    """Reject row subsampling without a frequency: LightGBM would silently ignore it."""

    def first(names, default):
        # LightGBM resolves aliases by priority: the main name comes first.
        return next((params[name] for name in names if name in params), default)

    fractions = [
        first(("bagging_fraction", "sub_row", "subsample", "bagging"), 1.0),
        params.get("pos_bagging_fraction", 1.0),
        params.get("neg_bagging_fraction", 1.0),
    ]
    frequency = first(("bagging_freq", "subsample_freq"), 0)
    if min(fractions) < 1.0 and frequency <= 0:
        raise ValueError(
            "subsample/bagging_fraction < 1 needs subsample_freq (bagging_freq) > 0; "
            "otherwise LightGBM ignores it."
        )


class LightGBMModel(BaseModel):
    def __init__(self, **params: Any):
        self.log_target = bool(params.pop("log_target", True))
        _check_row_subsampling(params)
        self.params = {**LIGHTGBM_DEFAULTS, **params}
        self.model = LGBMRegressor(**self.params)

    def fit(self, train_data, y=None, valid_data=None):
        X, target, _ = unpack_model_dataset(train_data, y)
        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        fitted_target = np.log1p(target) if self.log_target else target
        self.model.fit(X, fitted_target, categorical_feature=categorical_columns)
        return self

    def predict(self, data):
        X, _, _ = unpack_model_dataset(data)
        prediction = self.model.predict(X)
        return np.expm1(prediction) if self.log_target else prediction

    def get_params(self):
        return {**self.params, "log_target": self.log_target}
