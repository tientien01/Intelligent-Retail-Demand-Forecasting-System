"""Model-specific preprocessing for tabular estimators."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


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
):
    """Build a fold-safe imputation, scaling, and one-hot pipeline.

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
    if plain_numeric:
        transformers.append(("numeric", _numeric_pipeline(to_float, dtype), plain_numeric))
    if log_numeric:
        transformers.append(("log1p_numeric", _numeric_pipeline(log1p_nonnegative, dtype), log_numeric))

    # sparse_threshold=0: always a dense array (the numeric block is dense anyway).
    return ColumnTransformer(transformers=transformers, sparse_threshold=0)
