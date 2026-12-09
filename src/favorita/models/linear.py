"""Lienar model adapters implementing the shared forecasting contract."""

from typing import Any

import numpy as np


from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


from ..features.builder import (
    build_sklearn_preprocessor,
    get_feature_columns_by_type,
)
from .contracts import BaseModel, unpack_model_dataset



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
        )
        self.model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", Ridge(**self.params)),
            ]
        )
        fitted_target = np.log1p(target) if self.log_target else target
        self.model.fit(X, fitted_target)
        return self

    def predict(self, data):
        if self.model is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        X, _, _ = unpack_model_dataset(data)
        prediction = self.model.predict(X)
        return np.expm1(prediction) if self.log_target else prediction

    def get_params(self):
        return {**self.params, "log_target": self.log_target}

