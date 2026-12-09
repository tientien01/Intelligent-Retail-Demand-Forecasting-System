"""Backward-compatible exports for model adapters."""

from .preprocess import build_sklearn_preprocessor, get_feature_columns_by_type

__all__ = ["build_sklearn_preprocessor", "get_feature_columns_by_type"]
