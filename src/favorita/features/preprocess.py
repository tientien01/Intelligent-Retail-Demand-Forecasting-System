"""Model-specific preprocessing for tabular estimators."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

def build_sklearn_preprocessor(categorical_columns: list, numeric_columns: list):
    """Build a fold-safe imputation, scaling, and one-hot pipeline."""

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                categorical_transformer,
                categorical_columns,
            ),
            (
                "numeric",
                numeric_transformer,
                numeric_columns,
            ),
        ]
    )
    return preprocessor
