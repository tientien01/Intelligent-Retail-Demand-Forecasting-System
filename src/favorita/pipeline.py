"""Shared train, predict, evaluate, and tracking pipeline."""

from __future__ import annotations

import gc
import time
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .config import ID_COLUMNS, PREDICTION_COLUMNS
from .evaluation.metrics import ModelEvaluator
from .models.contracts import ModelDataset
from .models.factory import ModelFactory
from .validation.contracts import get_fold_data


def _build_dataset(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    fold_id: int,
) -> ModelDataset:
    """Build the common input object while preserving the source frame."""

    feature_index = pd.Index(feature_columns)
    duplicate_columns = feature_index[feature_index.duplicated()].unique().tolist()
    if duplicate_columns:
        raise ValueError(
            "feature_columns contains duplicate names: "
            f"{duplicate_columns}"
        )

    missing_columns = [column for column in feature_columns if column not in frame.columns]
    if missing_columns:
        raise KeyError(f"Feature columns missing from frame: {missing_columns}")

    return ModelDataset(
        features=frame[feature_columns],
        target=frame[target_col].to_numpy(),
        frame=frame,
        metadata={"fold_id": fold_id, "target_col": target_col},
    )


def add_horizon_day(prediction_df: pd.DataFrame, train_end) -> pd.DataFrame:
    """Set ``horizon_day = (date - train_end).days`` (1..15 in a fold window), in place."""

    prediction_df["horizon_day"] = (
        pd.to_datetime(prediction_df["date"]) - pd.Timestamp(train_end)
    ).dt.days.astype("int16")
    return prediction_df


def run_fold(
    fold_id: int,
    train_fold_df: pd.DataFrame,
    valid_fold_df: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    model_config: Mapping[str, Any],
):
    """Train, predict, and evaluate one model on one validation fold.

    The model family is intentionally not inspected here. All adapters use
    the same ``fit`` and ``predict`` contract.
    """

    model_name = model_config["model_name"]
    model_family = model_config["model_family"]
    train_data = _build_dataset(
        train_fold_df, feature_columns, target_col, fold_id
    )
    valid_data = _build_dataset(
        valid_fold_df, feature_columns, target_col, fold_id
    )

    model = ModelFactory.create(dict(model_config))
    start_time = time.perf_counter()
    model.fit(train_data=train_data, valid_data=valid_data)
    y_pred = np.asarray(model.predict(valid_data))
    runtime_seconds = time.perf_counter() - start_time

    y_true = valid_data.target
    y_pred_clipped = np.clip(y_pred, a_min=0, a_max=None)
    metrics = ModelEvaluator().evaluate(y_true=y_true, y_pred=y_pred)

    prediction_df = valid_fold_df[ID_COLUMNS].copy()
    prediction_df["fold_id"] = fold_id
    prediction_df["model_name"] = model_name
    prediction_df["y_true"] = y_true
    prediction_df["y_pred"] = y_pred
    prediction_df["y_pred_clipped"] = y_pred_clipped
    prediction_df = prediction_df[PREDICTION_COLUMNS]

    fold_metrics = pd.DataFrame(
        [
            {
                "fold_id": fold_id,
                "model_name": model_name,
                "model_family": model_family,
                "rmsle": metrics["rmsle"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "bias": metrics["bias"],
                "row_count": metrics["row_count"],
                "runtime_seconds": runtime_seconds,
            }
        ]
    )
    return model, prediction_df, fold_metrics


def run_model_across_folds(
    df: pd.DataFrame,
    fold_table: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    model_config: Mapping[str, Any],
    fold_data_fn: Callable[[pd.Series], tuple[pd.DataFrame, pd.DataFrame]] | None = None,
):
    """Run the same model contract independently on every fold.

    ``fold_data_fn(fold_row) -> (train_df, valid_df)`` replaces the default
    date slicing of ``df`` (``get_fold_data``), e.g. to build leakage-free
    features per fold. The prediction table carries ``horizon_day`` =
    ``(date - train_end).days``.
    """

    prediction_list = []
    metrics_list = []
    total_folds = len(fold_table)

    for _, fold_row in fold_table.iterrows():
        fold_id = int(fold_row["fold_id"])
        if fold_data_fn is None:
            train_fold_df, valid_fold_df = get_fold_data(df, fold_id, fold_table)
        else:
            train_fold_df, valid_fold_df = fold_data_fn(fold_row)
        _, prediction_df, fold_metrics_df = run_fold(
            fold_id=fold_id,
            train_fold_df=train_fold_df,
            valid_fold_df=valid_fold_df,
            feature_columns=feature_columns,
            target_col=target_col,
            model_config=model_config,
        )
        add_horizon_day(prediction_df, fold_row["train_end"])
        prediction_list.append(prediction_df)
        metrics_list.append(fold_metrics_df)
        print(f"{model_config['model_name']} | Fold {fold_id}/{total_folds} completed.")
        del train_fold_df, valid_fold_df
        gc.collect()

    return (
        pd.concat(prediction_list, ignore_index=True),
        pd.concat(metrics_list, ignore_index=True),
    )


def aggregate_fold_metrics(fold_metrics_table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold metrics using the same schema for every model family."""

    return pd.DataFrame(
        [
            {
                "model_name": fold_metrics_table["model_name"].iloc[0],
                "model_family": fold_metrics_table["model_family"].iloc[0],
                "rmsle": fold_metrics_table["rmsle"].mean(),
                "mae": fold_metrics_table["mae"].mean(),
                "rmse": fold_metrics_table["rmse"].mean(),
                "bias": fold_metrics_table["bias"].mean(),
                "row_count": fold_metrics_table["row_count"].sum(),
                "runtime_seconds": fold_metrics_table["runtime_seconds"].sum(),
            }
        ]
    )


def _log_result_to_mlflow(tracker, run, result, model_config, config_snapshot):
    """Log common benchmark output without coupling models to MLflow."""

    tracker.log_params(
        {
            "model_name": model_config["model_name"],
            "model_family": model_config["model_family"],
            **model_config.get("params", {}),
        },
        run=run,
    )
    tracker.log_config(config_snapshot or {"model_config": dict(model_config)}, run=run)

    aggregate = result["aggregate_metrics_df"].iloc[0]
    tracker.log_metrics(
        {
            key: aggregate[key]
            for key in ("rmsle", "mae", "rmse", "bias", "runtime_seconds")
        },
        run=run,
    )
    for _, row in result["fold_metrics_table"].iterrows():
        tracker.log_metrics(
            {
                "rmsle": row["rmsle"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "bias": row["bias"],
            },
            run=run,
            step=int(row["fold_id"]),
        )


def run_model_selection(
    df: pd.DataFrame,
    fold_table: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    model_config: Mapping[str, Any],
    tracker=None,
    tracking_tags: Mapping[str, Any] | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
):
    """Run a model benchmark and optionally record it in MLflow.

    When ``tracker`` is supplied it must be an ``MlflowTracker``. Tracking is
    intentionally explicit so callers cannot accidentally run an experiment
    without deciding where it should be recorded.
    """

    def execute():
        prediction_table, fold_metrics_table = run_model_across_folds(
            df=df,
            fold_table=fold_table,
            feature_columns=feature_columns,
            target_col=target_col,
            model_config=model_config,
        )
        return {
            "prediction_table": prediction_table,
            "fold_metrics_table": fold_metrics_table,
            "aggregate_metrics_df": aggregate_fold_metrics(fold_metrics_table),
        }

    if tracker is None:
        return execute()

    tags = {
        "run_type": "model_benchmark",
        "model_name": model_config["model_name"],
        "model_family": model_config["model_family"],
        **dict(tracking_tags or {}),
    }
    with tracker.start_run(
        run_name=str(model_config["model_name"]),
        tags=tags,
    ) as run:
        result = execute()
        _log_result_to_mlflow(
            tracker,
            run,
            result,
            model_config,
            config_snapshot,
        )
        return result


# def run_baseline_fold(
#     fold_id,
#     train_fold_df,
#     valid_fold_df,
#     target_col,
#     baseline_name,
#     seasonal_window=4,
# ):
#     """Compatibility wrapper; baselines now use the shared model contract."""

#     params = {"target_col": target_col}
#     if baseline_name == "seasonal_average":
#         params["seasonal_window"] = seasonal_window
#     if baseline_name in {"lag_7", "lag_14", "lag_28"}:
#         params["lag_days"] = int(baseline_name.split("_")[1])

#     _, prediction_df, metrics_df = run_fold(
#         fold_id=fold_id,
#         train_fold_df=train_fold_df,
#         valid_fold_df=valid_fold_df,
#         feature_columns=[
#             column for column in train_fold_df.columns if column != target_col
#         ],
#         target_col=target_col,
#         model_config={
#             "model_name": baseline_name,
#             "model_family": "baseline",
#             "params": params,
#         },
#     )
#     return prediction_df, metrics_df, None


# def run_baseline_across_folds(
#     df,
#     fold_table,
#     target_col,
#     baseline_name,
#     seasonal_window=4,
# ):
#     """Compatibility wrapper for existing notebooks and callers."""

#     params = {"target_col": target_col}
#     if baseline_name == "seasonal_average":
#         params["seasonal_window"] = seasonal_window
#     if baseline_name in {"lag_7", "lag_14", "lag_28"}:
#         params["lag_days"] = int(baseline_name.split("_")[1])

#     feature_columns = [column for column in df.columns if column != target_col]
#     prediction_df, metrics_df = run_model_across_folds(
#         df=df,
#         fold_table=fold_table,
#         feature_columns=feature_columns,
#         target_col=target_col,
#         model_config={
#             "model_name": baseline_name,
#             "model_family": "baseline",
#             "params": params,
#         },
#     )
#     return prediction_df, metrics_df
