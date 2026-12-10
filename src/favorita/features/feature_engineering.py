
"""Public feature-engineering entry points.

The implementation is split into small modules so notebooks can compose model
presets without copying feature logic.
"""

from .calendar import add_calendar_features
from .presets import (
    build_common_features,
    build_deep_learning_features,
    build_fold_dataset,
    build_fold_features,
    build_linear_features,
    build_tree_features,
)

__all__ = [
    "add_calendar_features",
    "build_common_features",
    "build_fold_dataset",
    "build_fold_features",
    "build_linear_features",
    "build_tree_features",
    "build_deep_learning_features",
]
