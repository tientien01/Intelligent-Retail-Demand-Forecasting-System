"""Generic Optuna runner built on top of the model-selection pipeline."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from ..pipeline import run_model_selection


SearchSpace = Callable[[Any], Mapping[str, Any]]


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
    contract as a normal benchmark.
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
            tracker.log_params(trial_params, run=run)
            result = run_model_selection(
                df=df,
                fold_table=fold_table,
                feature_columns=feature_columns,
                target_col=target_col,
                model_config=model_config,
            )
            aggregate = result["aggregate_metrics_df"].iloc[0].to_dict()
            tracker.log_metrics(aggregate, run=run)

            score = float(aggregate["rmsle"])
            trial.set_user_attr("mlflow_run_id", run.run_id)
            return score

    study.optimize(objective, n_trials=n_trials)
    return study
