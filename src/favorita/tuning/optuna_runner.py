"""Optuna runners built on top of the model-selection pipeline."""

from __future__ import annotations

import numbers
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..pipeline import run_fold, run_model_selection


SearchSpace = Callable[[Any], Mapping[str, Any]]


def _is_metric(value: Any) -> bool:
    """Real numbers only: ``bool`` is an ``int`` subclass but not a metric."""

    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def run_optuna_study(
    *,
    base_model_config: Mapping[str, Any],
    search_space: SearchSpace,
    df,
    fold_table,
    feature_columns: list[str],
    target_col: str,
    tracker,
    n_trials: int,
    direction: str = "minimize",
    study_name: str | None = None,
    seed: int | None = None,
):
    """Tune any registered model and log every trial to MLflow.

    ``search_space`` receives an Optuna trial and returns only the model
    parameters. The model itself still follows the same factory and runner
    contract as a normal benchmark. Numeric aggregate fields go to
    ``log_metrics``; the rest (e.g. ``model_name``) go to ``log_params``.
    """

    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler,
    )

    def objective(trial):
        trial_params = dict(search_space(trial))
        model_config = {
            **dict(base_model_config),
            "params": {
                **dict(base_model_config.get("params", {})),
                **trial_params,
            },
        }

        run_name = (
            f"{model_config['model_name']}_trial_{trial.number}"
        )
        tags = {
            "run_type": "optuna_trial",
            "model_name": model_config["model_name"],
            "model_family": model_config["model_family"],
            "trial_number": trial.number,
        }

        with tracker.start_run(run_name=run_name, tags=tags, nested=True) as run:
            result = run_model_selection(
                df=df,
                fold_table=fold_table,
                feature_columns=feature_columns,
                target_col=target_col,
                model_config=model_config,
            )
            aggregate = result["aggregate_metrics_df"].iloc[0].to_dict()
            metrics = {k: float(v) for k, v in aggregate.items() if _is_metric(v)}
            others = {k: v for k, v in aggregate.items() if not _is_metric(v)}
            tracker.log_params({**trial_params, **others}, run=run)
            tracker.log_metrics(metrics, run=run)

            score = float(aggregate["rmsle"])
            trial.set_user_attr("mlflow_run_id", run.run_id)
            return score

    study.optimize(objective, n_trials=n_trials)
    return study


def default_lightgbm_space(trial) -> dict[str, Any]:
    """R4 LightGBM search space (bagging is on in every trial: ``bagging_freq=1``).

    ``n_estimators`` is searched together with ``learning_rate``: a fixed tree
    count would favour whichever rate happens to fit it.
    """

    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": 1,
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
    }


def best_lightgbm_params(study) -> dict[str, Any]:
    """Full parameters of the best ``tune_lightgbm`` trial.

    ``study.best_params`` lists only sampled values; constants returned by the
    search space (e.g. ``bagging_freq=1``) and ``base_params`` are missing, so
    a refit from it is a different model.
    """

    return dict(study.best_trial.user_attrs["params"])


def tune_lightgbm(
    fold_data: Sequence[tuple[Any, Any, Any]],
    columns: list[str],
    base_params: Mapping[str, Any],
    n_trials: int,
    timeout: float | None = None,
    seed: int = 42,
    search_space: SearchSpace | None = None,
    target_col: str = "sales",
    selection_folds: Sequence[int] = (1, 2, 3, 4),
):
    """Tune LightGBM on prebuilt fold tables; no MLflow.

    ``fold_data`` is a list of ``(fold_row, train_df, valid_df)``. Only the
    folds in ``selection_folds`` are fitted and scored (the holdout fold is
    never read, even if present in ``fold_data``). The objective is the mean
    RMSLE over those folds, each scored by ``pipeline.run_fold``; the running
    mean is reported after every fold so a ``MedianPruner`` can stop a poor
    trial early. ``base_params`` (``n_estimators``, ``log_target``,
    seeds, ...) are kept; the search space overrides only what it returns.
    Per-fold RMSLE and the full parameter set (base, search space and its
    constants) are stored in the trial user attrs. Returns the Study; refit
    with ``best_lightgbm_params(study)``, not ``study.best_params``.
    """

    import optuna

    selection = {int(f) for f in selection_folds}
    fold_data = [item for item in fold_data if int(item[0]["fold_id"]) in selection]
    if not fold_data:
        raise ValueError(f"fold_data has no fold in selection_folds {sorted(selection)}")
    space = search_space or default_lightgbm_space
    base = dict(base_params)

    def objective(trial):
        params = {**base, **dict(space(trial))}
        model_config = {
            "model_name": f"lightgbm_trial_{trial.number}",
            "model_family": "lightgbm",
            "params": params,
        }
        scores: dict[str, float] = {}
        for step, (fold_row, train_df, valid_df) in enumerate(fold_data):
            fold_id = int(fold_row["fold_id"])
            _, _, metrics = run_fold(
                fold_id=fold_id,
                train_fold_df=train_df,
                valid_fold_df=valid_df,
                feature_columns=columns,
                target_col=target_col,
                model_config=model_config,
            )
            scores[str(fold_id)] = float(metrics["rmsle"].iloc[0])
            trial.report(float(np.mean(list(scores.values()))), step)
            if trial.should_prune():
                trial.set_user_attr("fold_rmsle", scores)
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_rmsle", scores)
        trial.set_user_attr("params", params)
        return float(np.mean(list(scores.values())))

    def report(study, trial):
        if trial.value is None:
            print(f"trial {trial.number}: {trial.state.name}", flush=True)
            return
        shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in trial.params.items()}
        print(
            f"trial {trial.number}: rmsle={trial.value:.5f} best={study.best_value:.5f} {shown}",
            flush=True,
        )

    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        )
        study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[report])
    finally:
        optuna.logging.set_verbosity(previous)
    return study
