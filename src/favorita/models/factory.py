"""Model registry and factory.

Model implementations live in their own modules. This file only wires model
names to classes and creates adapters from configuration, so the validation
pipeline does not need model-family-specific branches.
"""

from typing import Any

from .baseline import (
    GlobalMeanBaseline,
    LagBaseline,
    LogWeekdayProfileBaseline,
    NaiveBaseline,
    SeasonalAverageBaseline,
    StoreFamilyMeanBaseline,
)
from .contracts import BaseModel
from .tree_based import CatBoostModel, XGBoostModel, LightGBMModel
from .linear import RidgeModel

class ModelRegistry:
    """Registry for model adapters keyed by configuration name."""

    _models: dict[str, type[BaseModel]] = {}

    @classmethod
    def register(cls, name: str, model_class: type[BaseModel]) -> None:
        if not issubclass(model_class, BaseModel):
            raise TypeError(f"{model_class.__name__} must inherit from BaseModel.")
        cls._models[name] = model_class

    @classmethod
    def get(cls, name: str) -> type[BaseModel]:
        try:
            return cls._models[name]
        except KeyError as exc:
            raise ValueError(f"Unsupported model: {name}") from exc


# Built-in adapters. A new model only needs an import and one registration
# line here; the training and tracking pipeline remains unchanged.
ModelRegistry.register("lightgbm", LightGBMModel)
ModelRegistry.register("xgboost", XGBoostModel)
ModelRegistry.register("ridge", RidgeModel)
ModelRegistry.register("catboost", CatBoostModel)
ModelRegistry.register("global_mean", GlobalMeanBaseline)
ModelRegistry.register("naive", NaiveBaseline)
ModelRegistry.register("lag_7", LagBaseline)
ModelRegistry.register("lag_14", LagBaseline)
ModelRegistry.register("lag_28", LagBaseline)
ModelRegistry.register("seasonal_average", SeasonalAverageBaseline)
ModelRegistry.register("store_family_mean", StoreFamilyMeanBaseline)
ModelRegistry.register("log_weekday_profile", LogWeekdayProfileBaseline)


class ModelFactory:
    """Create a model adapter from a model configuration."""

    @staticmethod
    def create(model_config: dict[str, Any]) -> BaseModel:
        model_family = model_config["model_family"]
        model_name = model_config.get("model_name", model_family)

        # Baselines are registered by their concrete model name because
        # several baseline algorithms share the "baseline" family.
        registry_key = model_name if model_family == "baseline" else model_family
        model_class = ModelRegistry.get(registry_key)
        return model_class(**model_config.get("params", {}))
