"""Compatibility helpers around the shared model contract."""

import numpy as np


class ModelTrainer:
    """Train any model adapter without knowing its model family."""

    def train(
        self,
        model,
        train_data=None,
        y=None,
        valid_data=None,
        X=None,
    ):
        # ``X`` remains supported for existing callers while new code uses
        # the model-neutral ``train_data`` name.
        if train_data is None:
            train_data = X
        if train_data is None:
            raise ValueError("train_data is required.")
        model.fit(train_data, y=y, valid_data=valid_data)
        return model


class ModelPredictor:
    """Normalize adapter predictions to a NumPy array."""

    def predict(self, model, data=None, X=None):
        if data is None:
            data = X
        if data is None:
            raise ValueError("data is required.")
        return np.asarray(model.predict(data))
