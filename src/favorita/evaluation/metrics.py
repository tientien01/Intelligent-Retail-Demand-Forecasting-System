import numpy as np

def calculate_rmsle(y_true, y_pred):
    y_pred_clipped = np.clip(y_pred, a_min=0, a_max=None)
    return np.sqrt(np.mean((np.log1p(y_pred_clipped) - np.log1p(y_true)) ** 2))

def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def calculate_bias(y_true, y_pred):
    return np.mean(y_pred - y_true)

class ModelEvaluator:
    def evaluate(self, y_true, y_pred):
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length.")
        
        y_pred_clipped = np.clip(y_pred, a_min=0, a_max=None)
        return {
            "rmsle": calculate_rmsle(y_true, y_pred_clipped),
            "mae": calculate_mae(y_true, y_pred_clipped),
            "rmse": calculate_rmse(y_true, y_pred_clipped),
            "bias": calculate_bias(y_true, y_pred_clipped),
            "row_count": len(y_true),
        }