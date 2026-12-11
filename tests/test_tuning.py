"""R4 acceptance tests: LightGBM tuning and the Optuna runner fix.

Source: docs/plans/active/r4-measured-improvement.md, "Contracts (Lead,
2026-12-10)" item 5. Kept tiny: 2 folds of the synthetic panel, one trial,
5 trees.
"""

import math
import numbers
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from favorita.validation.folds import build_validation_folds

from favorita.config import HORIZON
BASE_PARAMS = {
    "n_estimators": 5,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
    "log_target": True,
}


def _fold_data(data):
    from favorita.features.presets import build_fold_dataset

    folds = build_validation_folds(data.sales, n_folds=2, horizon_days=HORIZON)
    fold_data, columns = [], None
    for _, fold_row in folds.iterrows():
        train_df, valid_df, columns = build_fold_dataset(
            data.sales,
            fold_row,
            design="direct",
            n_cutoffs=4,
            step_days=7,
            horizon=HORIZON,
            stores_df=data.stores,
            holidays_df=data.holidays,
            oil_df=data.oil,
            transactions_df=data.transactions,
        )
        fold_data.append((fold_row, train_df, valid_df))
    return fold_data, columns


def _manual_mean_rmsle(fold_data, columns, params) -> float:
    from favorita.pipeline import run_fold

    scores = []
    for fold_row, train_df, valid_df in fold_data:
        _, _, metrics = run_fold(
            fold_id=int(fold_row["fold_id"]),
            train_fold_df=train_df,
            valid_fold_df=valid_df,
            feature_columns=columns,
            target_col="sales",
            model_config={"model_name": "manual", "model_family": "lightgbm", "params": dict(params)},
        )
        scores.append(float(metrics["rmsle"].iloc[0]))
    return float(np.mean(scores))


# Contract 5: tune_lightgbm returns an optuna.Study; objective = mean RMSLE over fold_data via run_fold
def test_tune_lightgbm_objective_is_mean_fold_rmsle(data):
    import optuna

    from favorita.tuning import tune_lightgbm

    fold_data, columns = _fold_data(data)
    study = tune_lightgbm(
        fold_data,
        columns,
        dict(BASE_PARAMS),
        n_trials=1,
        seed=42,
        search_space=lambda trial: {},
    )

    assert isinstance(study, optuna.Study)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(complete) == 1
    expected = _manual_mean_rmsle(fold_data, columns, BASE_PARAMS)
    assert study.best_value == pytest.approx(expected, rel=1e-7)


# Contract 5: default search space runs one trial to a finite score
def test_tune_lightgbm_default_search_space_runs(data):
    import optuna

    from favorita.tuning import tune_lightgbm

    fold_data, columns = _fold_data(data)
    study = tune_lightgbm(fold_data, columns, dict(BASE_PARAMS), n_trials=1, timeout=None)

    assert len(study.trials) == 1
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert math.isfinite(study.best_value) and study.best_value > 0


class FakeTracker:
    """Records calls the way MlflowTracker is used by run_optuna_study."""

    def __init__(self):
        self.metrics: list[dict] = []
        self.params: list[dict] = []

    @contextmanager
    def start_run(self, run_name=None, tags=None, nested=False, **kwargs):
        yield SimpleNamespace(run_id=f"fake-{len(self.metrics)}")

    def log_params(self, params, run=None, **kwargs):
        self.params.append(dict(params))

    def log_metrics(self, metrics, run=None, **kwargs):
        self.metrics.append(dict(metrics))


def _is_numeric(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


# Contract 5: run_optuna_study passes only numeric (int/float, not bool) values to log_metrics,
# so trial 0 no longer crashes on string fields such as model_name
def test_run_optuna_study_logs_only_numeric_metrics(data):
    import optuna

    from favorita.tuning import run_optuna_study

    df = data.sales.copy()
    df["dayofweek"] = df["date"].dt.day_of_week
    fold_table = build_validation_folds(df, n_folds=1, horizon_days=HORIZON)
    tracker = FakeTracker()

    study = run_optuna_study(
        base_model_config={
            "model_name": "lightgbm_tiny",
            "model_family": "lightgbm",
            "params": dict(BASE_PARAMS),
        },
        search_space=lambda trial: {"num_leaves": trial.suggest_int("num_leaves", 4, 8)},
        df=df,
        fold_table=fold_table,
        feature_columns=["onpromotion", "dayofweek"],
        target_col="sales",
        tracker=tracker,
        n_trials=1,
        seed=0,
    )

    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert tracker.metrics, "log_metrics was never called"
    for logged in tracker.metrics:
        assert "rmsle" in logged
        bad = {k: v for k, v in logged.items() if not _is_numeric(v)}
        assert not bad, f"non-numeric values passed to log_metrics: {bad}"


# R4 review: constants in the search space (bagging_freq=1) are not in study.best_params;
# the refit must use the full parameter set of the best trial and reproduce its score.
def test_best_lightgbm_params_keeps_search_space_constants(data):
    from favorita.tuning import best_lightgbm_params, tune_lightgbm

    def space(trial):
        return {
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 0.6),
            "bagging_freq": 1,
        }

    fold_data, columns = _fold_data(data)
    study = tune_lightgbm(fold_data, columns, dict(BASE_PARAMS), n_trials=1, seed=42, search_space=space)
    params = best_lightgbm_params(study)

    assert "bagging_freq" not in study.best_params
    assert params["bagging_freq"] == 1
    assert params["bagging_fraction"] == study.best_params["bagging_fraction"]
    for key, value in BASE_PARAMS.items():
        assert params[key] == value
    assert _manual_mean_rmsle(fold_data, columns, params) == pytest.approx(study.best_value, rel=1e-7)


# --- Phase 2-3 contract item 10 ----------------------------------------------


# Contract 10: the default space suggests n_estimators as an int in 200..1200, step 100
def test_default_lightgbm_space_suggests_n_estimators():
    import optuna

    from favorita.tuning.optuna_runner import default_lightgbm_space

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(5):
        trial = study.ask()
        params = default_lightgbm_space(trial)
        assert isinstance(params["n_estimators"], int)
        assert 200 <= params["n_estimators"] <= 1200 and params["n_estimators"] % 100 == 0
        dist = trial.distributions["n_estimators"]
        assert isinstance(dist, optuna.distributions.IntDistribution)
        assert (dist.low, dist.high, dist.step) == (200, 1200, 100)
        study.tell(trial, 1.0)


def _five_fold_data(data):
    from favorita.features.presets import build_fold_dataset

    folds = build_validation_folds(data.sales, n_folds=5, horizon_days=HORIZON)
    fold_data, columns = [], None
    for _, fold_row in folds.iterrows():
        train_df, valid_df, columns = build_fold_dataset(
            data.sales,
            fold_row,
            design="direct",
            n_cutoffs=2,
            step_days=7,
            horizon=HORIZON,
            stores_df=data.stores,
        )
        fold_data.append((fold_row, train_df, valid_df))
    return fold_data, columns


# Contract 10: tune_lightgbm fits and scores the selection folds (1-4) only; fold 5 is never used
def test_tune_lightgbm_never_uses_holdout_fold(data, monkeypatch):
    from favorita.tuning import optuna_runner, tune_lightgbm

    fold_data, columns = _five_fold_data(data)
    assert [int(row["fold_id"]) for row, _, _ in fold_data] == [1, 2, 3, 4, 5]

    seen: list[int] = []
    real_run_fold = optuna_runner.run_fold

    def spy(*args, **kwargs):
        seen.append(int(kwargs["fold_id"]) if "fold_id" in kwargs else int(args[0]))
        return real_run_fold(*args, **kwargs)

    monkeypatch.setattr(optuna_runner, "run_fold", spy)
    study = tune_lightgbm(fold_data, columns, dict(BASE_PARAMS), n_trials=2, seed=0, search_space=lambda t: {})

    assert seen, "run_fold never called"
    assert set(seen) == {1, 2, 3, 4}
    assert len(study.trials) == 2
