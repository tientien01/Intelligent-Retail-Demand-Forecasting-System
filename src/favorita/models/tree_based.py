"""Tabular model adapters implementing the shared forecasting contract."""

from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from .contracts import BaseModel, unpack_model_dataset


class LightGBMModel(BaseModel):
    def __init__(self, **params: Any):
        self.log_target = bool(params.pop("log_target", True))
        self.params = dict(params)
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


class XGBoostModel(BaseModel):
    def __init__(self, **params: Any):
        self.params = dict(params)
        self.model = XGBRegressor(**params, enable_categorical=True)

    def fit(self, train_data, y=None, valid_data=None):
        X, target, _ = unpack_model_dataset(train_data, y)
        self.model.fit(X, target)
        return self

    def predict(self, data):
        X, _, _ = unpack_model_dataset(data)
        return self.model.predict(X)

    def get_params(self):
        return dict(self.params)


class CatBoostModel(BaseModel):
    def __init__(self, **params: Any):
        self.params = dict(params)
        self.model = CatBoostRegressor(**params)

    def fit(self, train_data, y=None, valid_data=None):
        X, target, _ = unpack_model_dataset(train_data, y)
        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        self.model.fit(X, target, cat_features=categorical_columns)
        return self

    def predict(self, data):
        X, _, _ = unpack_model_dataset(data)
        return self.model.predict(X)

    def get_params(self):
        return dict(self.params)
