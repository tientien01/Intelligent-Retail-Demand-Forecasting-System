"""Contracts shared by all forecasting model adapters.

The runner only depends on this contract.  A model adapter may internally
work with a DataFrame, tensors, sequences, or a forecasting framework's
dataset, as long as it accepts :class:`ModelDataset` and returns aligned
predictions.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class ModelDataset:
    """Data passed from the validation runner to a model adapter."""

    features: Any
    target: Any | None = None
    frame: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ForecastModel(ABC):
    """Minimal lifecycle required by every model adapter.

    ``features`` can be tabular data or another representation.  The
    adapter owns any model-specific preparation, such as sequence creation,
    scaling, or framework-specific dataset construction.
    """

    @abstractmethod
    def fit(
        self,
        train_data: ModelDataset | Any,
        y: Any | None = None,
        valid_data: ModelDataset | Any | None = None,
    ) -> "ForecastModel":
        """Fit the model using training data only."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, data: ModelDataset | Any) -> Any:
        """Return one prediction for every row in ``data``."""
        raise NotImplementedError

    def get_params(self) -> dict[str, Any]:
        """Return serializable hyperparameters for MLflow and Optuna."""
        return {}

    def get_metadata(self) -> dict[str, Any]:
        """Return optional serializable model metadata."""
        return {}


# Backwards-compatible name for existing imports.
BaseModel = ForecastModel


def unpack_model_dataset(
    data: ModelDataset | Any,
    y: Any | None = None,
) -> tuple[Any, Any | None, pd.DataFrame | None]:
    """Return features, target, and source frame from model input."""

    if isinstance(data, ModelDataset):
        target = data.target if y is None else y
        return data.features, target, data.frame

    return data, y, data if isinstance(data, pd.DataFrame) else None
