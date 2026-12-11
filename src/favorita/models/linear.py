"""Ridge adapter and its preprocessing, implementing the shared forecasting contract.

The preprocessing (imputation, scaling, one-hot, log1p of level-scale inputs)
is Ridge-only: tree models take raw columns.
"""

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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


def get_feature_columns_by_type(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[list[str], list[str]]:
    """Return categorical and numeric columns in a stable order."""

    selected = df[feature_columns]
    categorical_columns = selected.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numeric_columns = selected.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    return categorical_columns, numeric_columns


def to_float(X, dtype=np.float64):
    """Cast a numeric block (mixed int8/int16/float32 columns) to one float dtype; NaN kept."""

    return np.asarray(X, dtype=dtype)


def log1p_nonnegative(X, dtype=np.float64):
    """``log1p`` of a level-scale block, clipped at 0 first; NaN stays NaN."""

    return np.log1p(np.clip(np.asarray(X, dtype=dtype), 0, None))


def _numeric_pipeline(first_step, dtype) -> Pipeline:
    return Pipeline(steps=[
        ("cast", FunctionTransformer(first_step, kw_args={"dtype": dtype})),
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])


def build_sklearn_preprocessor(
    categorical_columns: list,
    numeric_columns: list,
    log1p_columns: list | None = None,
    dtype=np.float64,
    onehot_columns: list | None = None,
):
    """Build a fold-safe imputation, scaling, and one-hot pipeline.

    ``onehot_columns`` are integer columns (e.g. ``dayofweek``) one-hot
    encoded instead of scaled; they must not also be in ``numeric_columns``.

    ``log1p_columns`` (a subset of ``numeric_columns``) get ``log1p`` (after
    clipping at 0) before imputation and scaling, so level-scale inputs match a
    ``log1p`` target. Output is one dense ``dtype`` matrix: 1.39M rows x ~190
    columns is ~2.1 GB in float64. float32 halves that, but Ridge's normal
    equations X'X are then numerically singular (one-hot store columns are
    collinear with city/state/type/cluster): Ridge silently falls back to SVD
    and one fit takes 150-700 s instead of ~2 s.
    """

    log1p_set = set(log1p_columns or [])
    log_numeric = [c for c in numeric_columns if c in log1p_set]
    plain_numeric = [c for c in numeric_columns if c not in log1p_set]

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=dtype)),
    ])

    transformers = [("categorical", categorical_transformer, categorical_columns)]
    if onehot_columns:
        integer_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=dtype)),
        ])
        transformers.append(("onehot_integer", integer_transformer, list(onehot_columns)))
    if plain_numeric:
        transformers.append(("numeric", _numeric_pipeline(to_float, dtype), plain_numeric))
    if log_numeric:
        transformers.append(("log1p_numeric", _numeric_pipeline(log1p_nonnegative, dtype), log_numeric))

    # sparse_threshold=0: always a dense array (the numeric block is dense anyway).
    return ColumnTransformer(transformers=transformers, sparse_threshold=0)


class RidgeModel(BaseModel):
    """Ridge on ``log1p`` target. ``onehot_columns``: integer feature columns
    (e.g. ``["dayofweek", "day"]``) one-hot encoded instead of used as one
    linear term; columns absent from the fitted frame are ignored."""

    def __init__(self, **params: Any):
        self.log_target = bool(params.pop("log_target", True))
        onehot = params.pop("onehot_columns", None)
        self.onehot_columns = list(onehot) if onehot else []
        self.params = dict(params)
        self.model = None

    def fit(self, train_data, y=None, valid_data=None):
        X, target, _ = unpack_model_dataset(train_data, y)
        feature_columns = X.columns.tolist()
        cat_cols, num_cols = get_feature_columns_by_type(X, feature_columns)
        onehot = [c for c in self.onehot_columns if c in num_cols]
        num_cols = [c for c in num_cols if c not in onehot]
        preprocessor = build_sklearn_preprocessor(
            categorical_columns=cat_cols,
            numeric_columns=num_cols,
            log1p_columns=log1p_input_columns(num_cols),
            onehot_columns=onehot,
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
        params = {**self.params, "log_target": self.log_target}
        if self.onehot_columns:
            params["onehot_columns"] = list(self.onehot_columns)
        return params
