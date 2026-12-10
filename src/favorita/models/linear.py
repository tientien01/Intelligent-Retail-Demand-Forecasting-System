"""Linear model adapters implementing the shared forecasting contract."""

import re
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from ..features.builder import (
    build_sklearn_preprocessor,
    get_feature_columns_by_type,
)
from .contracts import BaseModel, unpack_model_dataset

# Non-negative, level-scale inputs (same unit as sales or transactions). They
# get log1p so a linear model on a log1p target sees them on the same scale.
# Not included: sales_zero_rate_* (a share in [0, 1]), sales_days_since_sale
# (a count of days), onpromotion and holiday_x_onpromotion (item counts),
# oil prices and calendar columns.
LOG1P_INPUT_PATTERN = re.compile(
    r"^(sales_last|sales_mean_\d+|sales_std_\d+|sales_dow_mean_4w|transactions_mean_\d+)$"
)


def log1p_input_columns(columns: list[str]) -> list[str]:
    """Feature columns that the Ridge pipeline transforms with ``log1p``."""

    return [column for column in columns if LOG1P_INPUT_PATTERN.match(column)]


class RidgeModel(BaseModel):
    def __init__(self, **params: Any):
        self.log_target = bool(params.pop("log_target", True))
        self.params = dict(params)
        self.model = None

    def fit(self, train_data, y=None, valid_data=None):
        X, target, _ = unpack_model_dataset(train_data, y)
        feature_columns = X.columns.tolist()
        cat_cols, num_cols = get_feature_columns_by_type(X, feature_columns)
        preprocessor = build_sklearn_preprocessor(
            categorical_columns=cat_cols,
            numeric_columns=num_cols,
            log1p_columns=log1p_input_columns(num_cols),
        )
        self.model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", Ridge(**self.params)),
            ]
        )
        target = np.asarray(target, dtype=np.float64)
        fitted_target = np.log1p(target) if self.log_target else target
        self.model.fit(X, fitted_target)
        return self

    def predict(self, data):
        if self.model is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X, _, _ = unpack_model_dataset(data)
        prediction = np.asarray(self.model.predict(X), dtype=np.float64)
        return np.expm1(prediction) if self.log_target else prediction

    def get_params(self):
        return {**self.params, "log_target": self.log_target}
