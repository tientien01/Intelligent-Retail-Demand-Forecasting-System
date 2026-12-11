"""R4: measured improvement, one step at a time, starting from v1.

Reads the R3 artifacts (``--r3-dir``: ``predictions.parquet`` and
``fold_metrics.csv``) and builds the ablation table in SPEC order:

- reference: design A long lag (R3 ``lightgbm_A_long_lag``), shown for comparison,
  never part of the chain
- 1. design B, v1 (R3 ``lightgbm_G5``): the start of the chain
- 1b. R10 final (with ``--r10-dir``, when R10 kept any feature step): the
  R10 model's predictions, parity-checked against v1; every later retrain
  uses the R10 ``final_config.json`` feature options
- 2. zero-sales rule on the current best (window N chosen on the selection folds)
- 3. G6 encodings: LightGBM retrained on G5 + G6 columns
- 4. Optuna: LightGBM tuned on the selection folds, refit on every fold
- Ridge alpha (reference row, not in the chain): alpha chosen from
  ``RIDGE_ALPHAS`` on the selection folds, then refit on every fold
- 5. Ridge + current best LightGBM, blended in ``log1p`` space with the weight
  chosen on the selection folds

Each step builds on the best kept LightGBM so far. "Kept" follows
``ablation.ablation_table``: lower selection-fold mean RMSLE than the previous
kept step by more than ``TIE``. The selection folds are every fold except the
last (folds 1-4 on the full run); the last fold is the holdout: reported,
never used to decide. Every free choice (N, Optuna params, Ridge alpha,
ensemble weight) uses the selection folds only.

Outputs in ``--out``: ``ablation.csv``, ``fold_metrics.csv`` (R3 rows used +
new rows), ``fold_deltas.csv`` (per-fold deltas vs the previous kept step),
``predictions.parquet`` (R4-new models only), ``rmsle_by_horizon.csv`` and
``best_params.json`` (Optuna, Ridge alpha, ensemble weight).

Usage::

    uv run python -m favorita.experiments.r4_ablation [--data-dir data/raw]
        [--r3-dir artifacts/r3] [--r10-dir artifacts/r10] [--out artifacts/r4] [--quick]
        [--steps zero,g6,optuna,ridge_alpha,ensemble] [--n-trials 30] [--timeout 2700]
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from favorita.evaluation.metrics import ModelEvaluator
from favorita.experiments.ablation import TABLE_COLUMNS, TIE, ablation_table, paired_fold_deltas
from favorita.features.options import FeatureOptions
from favorita.features.presets import build_fold_dataset
from favorita.experiments.r1_designs import load_raw
from favorita.experiments.r3_results import (
    DESIGN_A_NAME,
    HORIZON,
    N_CUTOFFS,
    N_ESTIMATORS,
    N_FOLDS,
    QUICK,
    STEP_DAYS,
    _fit,
    _last_cutoffs,
    cumulative_features,
    lightgbm_params,
    rmsle_by_horizon,
)
from favorita.models.postprocess import choose_ensemble_weight, choose_zero_window, log_average, zero_recent_sales
from favorita.validation.folds import build_validation_folds

G6_COLUMNS = ["sales_ly", "sales_ly_mean_7", "family_mean_28", "store_mean_28"]
V1_NAME = "lightgbm_G5"
RIDGE_NAME = "ridge_G5"
STEPS = ("zero", "g6", "optuna", "ridge_alpha", "ensemble")
ZERO_CANDIDATES = (7, 14, 28, 56)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
KEY = ["fold_id", "date", "store_nbr", "family"]
PRED_COLUMNS = [
    "fold_id", "model_name", "date", "store_nbr", "family",
    "y_true", "y_pred", "y_pred_clipped", "horizon_day",
]
__all__ = ["ablation_table", "paired_fold_deltas", "run", "main"]


# --- helpers -----------------------------------------------------------------


def _key_index(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [
            frame["fold_id"].astype("int64").to_numpy(),
            pd.to_datetime(frame["date"]).to_numpy(),
            frame["store_nbr"].astype("int64").to_numpy(),
            frame["family"].astype(str).to_numpy(),
        ],
        names=KEY,
    ).sort_values()


def _assert_parity(reference: pd.DataFrame, predictions: pd.DataFrame, name: str) -> None:
    """Same keys per fold as v1, no duplicates."""

    left, right = _key_index(reference), _key_index(predictions)
    if right.has_duplicates:
        raise RuntimeError(f"{name}: duplicated prediction keys")
    if len(left) != len(right) or not left.equals(right):
        raise RuntimeError(
            f"{name}: prediction keys differ from {V1_NAME} "
            f"({len(right):,} rows vs {len(left):,})"
        )


def _score(predictions: pd.DataFrame, family: str, extra: dict) -> pd.DataFrame:
    """fold_metrics rows (R3 schema) for post-processed predictions."""

    rows = []
    for fold_id, group in predictions.groupby("fold_id", sort=True):
        metrics = ModelEvaluator().evaluate(
            group["y_true"].to_numpy(dtype=float), group["y_pred_clipped"].to_numpy(dtype=float)
        )
        rows.append(
            {
                "fold_id": int(fold_id),
                "model_name": group["model_name"].iloc[0],
                "model_family": family,
                **{k: metrics[k] for k in ("rmsle", "mae", "rmse", "bias", "row_count")},
                "runtime_seconds": np.nan,
                **extra,
            }
        )
    return pd.DataFrame(rows)


def _apply_zero(predictions: pd.DataFrame, sales: pd.DataFrame, folds: pd.DataFrame, n_days: int, name: str):
    parts = []
    for _, fold_row in folds.iterrows():
        fold_pred = predictions.loc[predictions["fold_id"].astype(int) == int(fold_row["fold_id"])]
        parts.append(zero_recent_sales(fold_pred, sales, fold_row["train_end"], n_days, model_name=name))
    return pd.concat(parts, ignore_index=True)


def _read_r3(r3_dir: Path, n_folds: int):
    pred_path, metrics_path = r3_dir / "predictions.parquet", r3_dir / "fold_metrics.csv"
    missing = [str(p) for p in (pred_path, metrics_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"R3 artifacts not found: {missing}. Run `python -m favorita.experiments.r3_results"
            f"{' --quick' if n_folds == QUICK['n_folds'] else ''} --out {r3_dir}` first."
        )
    fold_metrics = pd.read_csv(metrics_path)
    r3_folds = fold_metrics["fold_id"].nunique()
    if r3_folds != n_folds:
        raise ValueError(
            f"R3 artifacts in {r3_dir} have {r3_folds} folds but this run uses {n_folds}; "
            "re-run r3_results with the same --quick setting"
        )
    needed = [V1_NAME, DESIGN_A_NAME, RIDGE_NAME]
    predictions = pd.read_parquet(pred_path, filters=[("model_name", "in", needed)])
    absent = [n for n in needed if n not in set(predictions["model_name"])]
    if absent:
        raise ValueError(f"R3 predictions lack models {absent}")
    source = {
        "r3_dir": str(r3_dir.resolve()),
        "r3_predictions_mtime": datetime.fromtimestamp(pred_path.stat().st_mtime).isoformat(timespec="seconds"),
        "r3_fold_metrics_mtime": datetime.fromtimestamp(metrics_path.stat().st_mtime).isoformat(timespec="seconds"),
    }
    return fold_metrics, predictions, source


def _check_r3_folds(r3_pred: pd.DataFrame, r3_metrics: pd.DataFrame, folds: pd.DataFrame, n_cutoffs: int):
    """R3 v1 windows must equal this run's folds (same data, same settings)."""

    v1 = r3_pred.loc[r3_pred["model_name"] == V1_NAME]
    dates = pd.to_datetime(v1["date"]).groupby(v1["fold_id"].astype(int)).agg(["min", "max"])
    expected = folds.set_index(folds["fold_id"].astype(int))[["valid_start", "valid_end"]]
    if not (dates["min"].equals(expected["valid_start"].rename("min"))
            and dates["max"].equals(expected["valid_end"].rename("max"))):
        raise ValueError(f"R3 validation windows differ from this run's folds:\n{dates}\nvs\n{expected}")
    if "n_cutoffs" in r3_metrics:
        r3_cutoffs = set(r3_metrics["n_cutoffs"].dropna().astype(int))
        if r3_cutoffs and r3_cutoffs != {n_cutoffs}:
            raise ValueError(f"R3 used n_cutoffs={sorted(r3_cutoffs)}, this run uses {n_cutoffs}")


def _read_r10(r10_dir: Path):
    """Kept R10 feature options, and the final R10 model's predictions and fold rows.

    The final model is the last kept row of the R10 feature chain. Returns
    ``(options, name, predictions, fold_metrics)``; ``name`` is None (and the
    frames empty) when R10 kept no feature step.
    """

    paths = {name: r10_dir / name for name in
             ("final_config.json", "ablation.csv", "fold_metrics.csv", "predictions.parquet")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"R10 artifacts not found: {missing}. Run `python -m favorita.experiments.r10_feature_experiments "
            f"--out {r10_dir}` first."
        )
    options = FeatureOptions.from_dict(json.loads(paths["final_config.json"].read_text()))
    if options.encodings:
        raise ValueError("R10 final_config.json switches on encodings; G6 is an R4 step")
    ablation = pd.read_csv(paths["ablation.csv"])
    if "comparison" in ablation:
        ablation = ablation.loc[ablation["comparison"] == "feature_chain"]
    kept = ablation.loc[ablation["kept"].astype(bool)]
    if kept.empty:
        raise ValueError(f"{paths['ablation.csv']} has no kept row")
    name = str(kept["model_name"].iloc[-1])
    if name == V1_NAME:
        if options != FeatureOptions():
            raise ValueError(f"R10 kept no step but final_config.json is {options}")
        return options, None, pd.DataFrame(columns=PRED_COLUMNS), pd.DataFrame()
    predictions = pd.read_parquet(paths["predictions.parquet"], filters=[("model_name", "==", name)])
    metrics = pd.read_csv(paths["fold_metrics.csv"])
    metrics = metrics.loc[metrics["model_name"] == name]
    if predictions.empty or metrics.empty:
        raise ValueError(f"R10 artifacts in {r10_dir} lack rows for the final model {name!r}")
    return options, name, predictions[PRED_COLUMNS].reset_index(drop=True), metrics


def _ridge_train_cutoffs(r3_metrics: pd.DataFrame) -> int | None:
    """Training cutoffs R3 used for Ridge (None = all), so R4 Ridge fits match R3."""

    if "train_cutoffs" not in r3_metrics:
        return None
    values = set(r3_metrics.loc[r3_metrics["model_name"] == RIDGE_NAME, "train_cutoffs"].dropna().astype(str))
    if not values or values == {"all"}:
        return None
    if len(values) != 1:
        raise ValueError(f"R3 Ridge used several train_cutoffs settings: {sorted(values)}")
    return int(values.pop())


def _build_direct(data: dict, fold_row, n_cutoffs: int, options: FeatureOptions):
    """r3_results._build for design B, with feature ``options`` (G6 ``encodings``, R10 switches)."""

    start = time.perf_counter()
    train_df, valid_df, columns = build_fold_dataset(
        data["train"],
        fold_row,
        design="direct",
        n_cutoffs=n_cutoffs,
        step_days=STEP_DAYS,
        horizon=HORIZON,
        stores_df=data["stores"],
        holidays_df=data["holidays"],
        oil_df=data["oil"],
        transactions_df=data["transactions"],
        options=options,
    )
    seconds = time.perf_counter() - start
    print(
        f"[direct{' +G6' if options.encodings else ''}] fold {int(fold_row['fold_id'])}: train {len(train_df):,} rows, "
        f"valid {len(valid_df):,} rows, {len(columns)} features, built in {seconds:.1f}s",
        flush=True,
    )
    return train_df, valid_df, columns, seconds


class _Best:
    """Best kept LightGBM so far: how to rebuild it and its predictions."""

    def __init__(self, raw: pd.DataFrame, columns_group: str):
        self.raw = raw  # predictions before the zero rule
        self.final = raw  # predictions as scored in the table
        self.name = V1_NAME
        self.base = V1_NAME  # LightGBM name without the zero suffix
        self.extra_columns: list[str] = []
        self.params: dict | None = None
        self.zero_n: int | None = None
        self.columns_group = columns_group


def run(
    data_dir: str | Path = "data/raw",
    r3_dir: str | Path = "artifacts/r3",
    out: str | Path | None = "artifacts/r4",
    quick: bool = False,
    steps: Sequence[str] = STEPS,
    n_trials: int = 30,
    timeout: float | None = 2700,
    *,
    data: dict[str, pd.DataFrame] | None = None,
    r10_dir: str | Path | None = None,
) -> dict:
    """Run the R4 ablation and write its tables to ``out`` (skipped when None).

    ``quick`` = 2 folds, 8 training cutoffs, 100 trees (must match the R3 run).
    ``steps`` is a subset of ``STEPS``; skipped steps are absent from the
    table. ``r10_dir`` holds the R10 outputs: its kept feature options are
    used by every retrain and its final model starts the chain after v1.
    Returns ``ablation``, ``fold_deltas``, ``fold_metrics``, ``predictions``,
    ``rmsle_by_horizon``, ``best_params`` and ``folds``.
    """

    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps {sorted(unknown)}; choose from {STEPS}")
    settings = QUICK if quick else {"n_folds": N_FOLDS, "n_cutoffs": N_CUTOFFS, "n_estimators": N_ESTIMATORS}
    n_folds, n_cutoffs, n_estimators = settings["n_folds"], settings["n_cutoffs"], settings["n_estimators"]
    started = time.perf_counter()

    r3_dir = Path(r3_dir)
    r3_metrics, r3_pred, source = _read_r3(r3_dir, n_folds)
    if data is None:
        data = load_raw(Path(data_dir))
    sales = data["train"][["date", "store_nbr", "family", "sales"]]
    folds = build_validation_folds(data["train"], n_folds=n_folds, horizon_days=HORIZON)
    _check_r3_folds(r3_pred, r3_metrics, folds, n_cutoffs)
    fold_ids = sorted(int(f) for f in folds["fold_id"])
    holdout = fold_ids[-1]
    selection = tuple(fold_ids[:-1])
    print("Folds (validation windows):")
    print(folds[["fold_id", "train_end", "valid_start", "valid_end"]].to_string(index=False))
    print(f"Selection folds {list(selection)}, holdout fold {holdout}; R3 source {source}", flush=True)

    r3_pred = r3_pred.copy()
    v1_pred = r3_pred.loc[r3_pred["model_name"] == V1_NAME, PRED_COLUMNS].reset_index(drop=True)
    ridge_pred = r3_pred.loc[r3_pred["model_name"] == RIDGE_NAME, PRED_COLUMNS].reset_index(drop=True)
    for name, frame in ((RIDGE_NAME, ridge_pred), (DESIGN_A_NAME, r3_pred.loc[r3_pred["model_name"] == DESIGN_A_NAME])):
        _assert_parity(v1_pred, frame, name)

    used = r3_metrics["model_family"].eq("baseline") | r3_metrics["model_name"].isin([DESIGN_A_NAME, V1_NAME, RIDGE_NAME])
    metrics = [r3_metrics.loc[used].assign(source="r3")]
    reference_steps = [("reference: design A long lag (R1)", DESIGN_A_NAME)]
    table_steps = [("1. design B (v1)", V1_NAME)]
    new_predictions: list[pd.DataFrame] = []
    best = _Best(v1_pred, "G5")
    best_params: dict = {}
    lgbm_base = lightgbm_params(n_estimators)
    feature_options = FeatureOptions()

    def all_metrics() -> pd.DataFrame:
        return pd.concat(metrics, ignore_index=True)

    def table_now() -> pd.DataFrame:
        return ablation_table(
            all_metrics(), table_steps, selection_folds=selection, holdout_fold=holdout,
            tie=TIE, reference=reference_steps,
        )

    def record(label: str, preds: pd.DataFrame, fold_rows: pd.DataFrame, source: str = "r4") -> bool:
        """Add a step; return whether ablation_table keeps it (selection folds only)."""

        name = preds["model_name"].iloc[0]
        _assert_parity(v1_pred, preds, name)
        new_predictions.append(preds[PRED_COLUMNS])
        metrics.append(fold_rows.assign(source=source, step=label))
        table_steps.append((label, name))
        table = table_now()
        kept = bool(table["kept"].iloc[-1])
        row = table.iloc[-1]
        print(
            f"==> {label}: {name} selection mean (folds {list(selection)}) {row['rmsle_selection_mean']:.4f}, "
            f"delta vs previous kept {row['delta_vs_previous_kept']:+.4f} -> {'kept' if kept else 'not kept'}; "
            f"holdout fold {holdout} {row['rmsle_holdout']:.4f} (reported, not used); "
            f"all-fold mean {row['rmsle_mean']:.4f}",
            flush=True,
        )
        return kept

    # Step 1b: the R10 final model (kept feature options) on top of v1.
    if r10_dir is not None:
        r10_options, r10_name, r10_pred, r10_metrics = _read_r10(Path(r10_dir))
        print(f"R10 final config: {r10_options}; final model {r10_name or V1_NAME}", flush=True)
        if r10_name is not None:
            r10_folds = sorted(int(f) for f in r10_metrics["fold_id"])
            if r10_folds != fold_ids:
                raise ValueError(f"R10 final model has folds {r10_folds}, this run uses {fold_ids}")
            r10_metrics = r10_metrics.drop(columns=["source", "step"], errors="ignore")
            if record("1b. R10 final", r10_pred, r10_metrics, source="r10"):
                best.raw = best.final = r10_pred
                best.base = best.name = r10_name
                feature_options = r10_options
            else:
                print("R10 final model not kept on these folds: R10 feature options are not used", flush=True)

    def with_zero(raw: pd.DataFrame, base_name: str) -> pd.DataFrame:
        if best.zero_n is None:
            return raw
        return _apply_zero(raw, sales, folds, best.zero_n, f"{base_name}_zero{best.zero_n}")

    # Step 2: zero-sales rule on the current best (v1, or the R10 final model).
    if "zero" in steps:
        n_days = choose_zero_window(best.raw, sales, folds, ZERO_CANDIDATES, selection)
        name = f"{best.base}_zero{n_days}"
        zeroed = _apply_zero(best.raw, sales, folds, n_days, name)
        print(f"Zero rule: N = {n_days} chosen on folds {list(selection)} from {ZERO_CANDIDATES}", flush=True)
        extra = {"design": "B_direct", "feature_group": "G5", "zero_window": n_days}
        if record(f"2. zero-sales rule (N={n_days})", zeroed, _score(zeroed, "lightgbm", extra)):
            best.zero_n, best.final, best.name = n_days, zeroed, name
        gc.collect()

    # Steps 3 and 4 retrain LightGBM; build the design-B frames once per fold.
    retrain = [s for s in ("g6", "optuna") if s in steps]
    kept_frames: dict[int, tuple] = {}
    build_options = dataclasses.replace(feature_options, encodings="g6" in steps)

    def frames(fold_row):
        fold_id = int(fold_row["fold_id"])
        if fold_id in kept_frames:
            return kept_frames[fold_id]
        return _build_direct(data, fold_row, n_cutoffs, build_options)

    def columns_for(available: list[str], extra_columns: list[str]) -> list[str]:
        """G5 + the R10 option columns + ``extra_columns`` (G6 only when asked for)."""

        g5 = set(cumulative_features("G5"))
        missing = (g5 | set(extra_columns)) - set(available)
        if missing:
            raise RuntimeError(f"design-B frame lacks columns {sorted(missing)}")
        option_columns = set(available) - g5 - set(G6_COLUMNS)
        wanted = g5 | option_columns | set(extra_columns)
        return [c for c in available if c in wanted]

    def fit_all(name: str, params: dict, extra_columns: list[str], extra: dict, keep_for_optuna: bool):
        preds, rows = [], []
        for _, fold_row in folds.iterrows():
            fold_id = int(fold_row["fold_id"])
            train_df, valid_df, available, seconds = frames(fold_row)
            columns = columns_for(available, extra_columns)
            config = {"model_name": name, "model_family": "lightgbm", "params": dict(params)}
            pred, fold_metrics = _fit(
                fold_row, train_df, valid_df, columns, config,
                {"design": "B_direct", "train_cutoffs": "all", "feature_build_seconds": seconds, **extra},
            )
            preds.append(pred)
            rows.append(fold_metrics)
            if keep_for_optuna and fold_id in selection:
                kept_frames[fold_id] = (train_df, valid_df, available, seconds)
            elif fold_id not in kept_frames:
                del train_df, valid_df
            gc.collect()
        fold_rows = pd.concat(rows, ignore_index=True)
        fold_rows["n_cutoffs"] = n_cutoffs
        fold_rows["n_estimators"] = params.get("n_estimators", np.nan)
        return pd.concat(preds, ignore_index=True), fold_rows

    if "g6" in steps:
        raw, fold_rows = fit_all(
            "lightgbm_G6", lgbm_base, G6_COLUMNS, {"feature_group": "G6"}, keep_for_optuna="optuna" in steps
        )
        final = with_zero(raw, "lightgbm_G6")
        if final is not raw:
            fold_rows = _score(final, "lightgbm", {"design": "B_direct", "feature_group": "G6",
                                                    "zero_window": best.zero_n})
        if record("3. G6 encodings", final, fold_rows):
            best.raw, best.final, best.base, best.name = raw, final, "lightgbm_G6", final["model_name"].iloc[0]
            best.extra_columns, best.columns_group = list(G6_COLUMNS), "G6"
        gc.collect()

    if "optuna" in steps:
        from favorita.tuning import best_lightgbm_params, tune_lightgbm

        fold_data, columns = [], None
        for _, fold_row in folds.iterrows():
            if int(fold_row["fold_id"]) not in selection:
                continue
            train_df, valid_df, available, seconds = frames(fold_row)
            kept_frames[int(fold_row["fold_id"])] = (train_df, valid_df, available, seconds)
            columns = columns_for(available, best.extra_columns)
            fold_data.append((fold_row, train_df, valid_df))
        print(f"Optuna: {n_trials} trials (timeout {timeout}s) on folds {list(selection)}, "
              f"{len(columns)} columns ({best.columns_group})", flush=True)
        tune_start = time.perf_counter()
        study = tune_lightgbm(
            fold_data, columns, dict(lgbm_base), n_trials, timeout=timeout, seed=42, selection_folds=selection
        )
        wall = time.perf_counter() - tune_start
        del fold_data
        tuned = best_lightgbm_params(study)
        best_params = {
            "best_params": study.best_params,
            "refit_params": tuned,
            "best_value_selection_mean_rmsle": float(study.best_value),
            "best_trial_fold_rmsle": study.best_trial.user_attrs["fold_rmsle"],
            "n_trials": len(study.trials),
            "wall_seconds": round(wall, 1),
            "selection_folds": list(selection),
            "feature_group": best.columns_group,
            "n_columns": len(columns),
        }
        print(f"Optuna best {study.best_value:.4f} after {len(study.trials)} trials in {wall:.0f}s: "
              f"{study.best_params}", flush=True)

        base_name = f"lightgbm_{best.columns_group}_optuna"
        raw, fold_rows = fit_all(base_name, tuned, best.extra_columns,
                                 {"feature_group": best.columns_group}, keep_for_optuna=False)
        kept_frames.clear()
        gc.collect()
        trial_rmsle = study.best_trial.user_attrs["fold_rmsle"]
        refit_rmsle = fold_rows.set_index(fold_rows["fold_id"].astype(int))["rmsle"]
        gaps = {f: float(refit_rmsle.loc[int(f)]) - v for f, v in trial_rmsle.items()}
        print(f"Refit vs best trial on selection folds (should be ~0): {gaps}", flush=True)
        best_params["refit_minus_trial_fold_rmsle"] = gaps
        final = with_zero(raw, base_name)
        if final is not raw:
            fold_rows = _score(final, "lightgbm", {"design": "B_direct", "feature_group": best.columns_group,
                                                    "zero_window": best.zero_n})
        if record("4. Optuna", final, fold_rows):
            best.raw, best.final, best.base, best.name = raw, final, base_name, final["model_name"].iloc[0]
            best.params = tuned
        gc.collect()

    # Ridge alpha: chosen on the selection folds, then refit on every fold. A
    # reference row (Ridge is the ensemble partner, not the chain's best model).
    ensemble_ridge, ensemble_ridge_name = ridge_pred, RIDGE_NAME
    if "ridge_alpha" in steps:
        ridge_cutoffs = _ridge_train_cutoffs(r3_metrics)
        ordered = [f for f in fold_ids if f in selection] + [f for f in fold_ids if f not in selection]
        fold_by_id = {int(r["fold_id"]): r for _, r in folds.iterrows()}
        ridge_preds: dict[float, list[pd.DataFrame]] = {}
        ridge_rows: dict[float, list[pd.DataFrame]] = {}
        chosen = None
        for fold_id in ordered:
            fold_row = fold_by_id[fold_id]
            if fold_id not in selection and chosen is None:
                scores = {a: float(np.mean([float(r["rmsle"].iloc[0]) for r in ridge_rows[a]])) for a in RIDGE_ALPHAS}
                chosen = min(RIDGE_ALPHAS, key=lambda a: (scores[a], a))
                best_params["ridge_alpha"] = chosen
                best_params["ridge_alpha_selection_mean_rmsle"] = scores
                print(f"Ridge alpha = {chosen:g} chosen on folds {list(selection)}: "
                      f"{ {f'{a:g}': round(v, 5) for a, v in scores.items()} }", flush=True)
            alphas = RIDGE_ALPHAS if fold_id in selection else (chosen,)
            train_df, valid_df, available, seconds = kept_frames.pop(fold_id, None) or frames(fold_row)
            train_df = _last_cutoffs(train_df, ridge_cutoffs)
            columns = columns_for(available, [])
            for alpha in alphas:
                config = {"model_name": f"{RIDGE_NAME}_alpha{alpha:g}", "model_family": "ridge",
                          "params": {"alpha": float(alpha)}}
                pred, fold_metrics_row = _fit(
                    fold_row, train_df, valid_df, columns, config,
                    {"design": "B_direct", "feature_group": "G5", "ridge_alpha": float(alpha),
                     "train_cutoffs": "all" if ridge_cutoffs is None else str(ridge_cutoffs),
                     "feature_build_seconds": seconds},
                )
                ridge_preds.setdefault(alpha, []).append(pred)
                ridge_rows.setdefault(alpha, []).append(fold_metrics_row)
                gc.collect()
            del train_df, valid_df
            gc.collect()
        if chosen is None:  # every fold is a selection fold
            scores = {a: float(np.mean([float(r["rmsle"].iloc[0]) for r in ridge_rows[a]])) for a in RIDGE_ALPHAS}
            chosen = min(RIDGE_ALPHAS, key=lambda a: (scores[a], a))
            best_params["ridge_alpha"] = chosen
            best_params["ridge_alpha_selection_mean_rmsle"] = scores
        ensemble_ridge_name = f"{RIDGE_NAME}_alpha{chosen:g}"
        ensemble_ridge = pd.concat(ridge_preds[chosen], ignore_index=True)[PRED_COLUMNS]
        _assert_parity(v1_pred, ensemble_ridge, ensemble_ridge_name)
        new_predictions.append(ensemble_ridge)
        metrics.append(pd.concat(ridge_rows[chosen], ignore_index=True).assign(source="r4", step="ridge alpha"))
        reference_steps.append(("reference: Ridge G5 (R3, alpha 1)", RIDGE_NAME))
        reference_steps.append((f"reference: Ridge G5 alpha {chosen:g} (selection folds)", ensemble_ridge_name))
        del ridge_preds, ridge_rows
    kept_frames.clear()
    gc.collect()

    if "ensemble" in steps:
        weight = choose_ensemble_weight(best.raw, ensemble_ridge, selection_folds=selection)
        best_params["ensemble_weight"] = weight
        print(f"Ensemble weight on {best.base} = {weight:g} chosen on folds {list(selection)} "
              f"(partner {ensemble_ridge_name})", flush=True)
        base_name = f"ensemble_{ensemble_ridge_name}_{best.base}"
        blended = log_average(best.raw, ensemble_ridge, weight, model_name=base_name)
        blended["horizon_day"] = blended["horizon_day"].astype("int16")
        final = with_zero(blended, base_name)
        extra = {"feature_group": best.columns_group, "zero_window": best.zero_n,
                 "ensemble_weight": weight}
        if record(f"5. Ridge+LightGBM blend (w={weight:g})", final, _score(final, "ensemble", extra)):
            best.final, best.name = final, final["model_name"].iloc[0]

    fold_metrics = all_metrics()
    ablation = table_now()
    fold_deltas = paired_fold_deltas(fold_metrics, ablation, selection_folds=selection)
    baseline_means = fold_metrics.loc[fold_metrics["model_family"] == "baseline"].groupby("model_name")["rmsle"].mean()
    ablation["best_baseline"] = baseline_means.idxmin()
    ablation["holdout_fold"] = holdout
    ablation["selection_folds"] = " ".join(str(f) for f in selection)
    ablation["validation_window"] = f"{folds['valid_start'].min().date()} -> {folds['valid_end'].max().date()}"
    for key, value in source.items():
        ablation[key] = value

    prediction_table = (
        pd.concat(new_predictions, ignore_index=True) if new_predictions else pd.DataFrame(columns=PRED_COLUMNS)
    )
    shown_models = [name for _, name in reference_steps + table_steps]
    horizon_source = pd.concat(
        [r3_pred.loc[r3_pred["model_name"].isin([DESIGN_A_NAME, V1_NAME, RIDGE_NAME]), PRED_COLUMNS],
         prediction_table],
        ignore_index=True,
    )
    horizon_source["family"] = horizon_source["family"].astype(str)
    by_horizon = rmsle_by_horizon(horizon_source)[shown_models]

    if out is not None:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        ablation.to_csv(out_dir / "ablation.csv", index=False)
        fold_deltas.to_csv(out_dir / "fold_deltas.csv", index=False)
        fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
        stored = prediction_table.copy()
        stored["family"] = stored["family"].astype(str)
        stored.to_parquet(out_dir / "predictions.parquet", index=False)
        by_horizon.to_csv(out_dir / "rmsle_by_horizon.csv")
        if best_params:
            (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2, default=float))

    window = ablation["validation_window"].iloc[0]
    print(
        f"\nR4 ablation ({len(folds)} folds x {HORIZON} days, {window}; holdout fold {holdout}, "
        f"selection folds {list(selection)}; best baseline {ablation['best_baseline'].iloc[0]}; "
        f"tie {TIE}; R3 source {source['r3_predictions_mtime']}):"
    )
    with pd.option_context("display.width", 220, "display.precision", 4):
        print(ablation[TABLE_COLUMNS].to_string(index=False))
    print(f"Current best: {best.name}")
    where = Path(out).resolve() if out is not None else "(not written)"
    print(f"\nOutputs in {where}; total {time.perf_counter() - started:.0f}s", flush=True)
    return {
        "ablation": ablation,
        "fold_deltas": fold_deltas,
        "fold_metrics": fold_metrics,
        "predictions": prediction_table,
        "rmsle_by_horizon": by_horizon,
        "best_params": best_params,
        "folds": folds,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/raw", help="raw Kaggle CSVs, relative to the cwd")
    parser.add_argument("--r3-dir", default="artifacts/r3", help="R3 outputs (predictions.parquet, fold_metrics.csv)")
    parser.add_argument(
        "--r10-dir", default=None,
        help="R10 outputs (final_config.json, ablation.csv, predictions.parquet); default: no R10 step",
    )
    parser.add_argument("--out", default="artifacts/r4")
    parser.add_argument("--quick", action="store_true", help="smoke run: 2 folds, 8 cutoffs, 100 trees")
    parser.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated subset of {','.join(STEPS)}")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=2700, help="Optuna wall-time cap in seconds")
    args = parser.parse_args(argv)
    steps = tuple(s.strip() for s in args.steps.split(",") if s.strip())
    run(args.data_dir, args.r3_dir, args.out, args.quick, steps, args.n_trials, args.timeout, r10_dir=args.r10_dir)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
