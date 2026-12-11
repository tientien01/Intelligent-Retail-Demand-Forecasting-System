"""R10: EDA-driven feature experiments, one switch at a time, from v1.

Reads the R3 artifacts (``--r3-dir``) and reuses R3 ``lightgbm_G5`` as v1
(the anchor). Each step switches on one ``FeatureOptions`` item on top of the
options kept so far, rebuilds the design-B frames, refits LightGBM with the R3
settings on every fold, and is kept by ``ablation.ablation_table``: lower
selection-fold mean RMSLE than the previous kept step by more than ``TIE``.
Selection folds = every fold except the last (folds 1-4 on the full run); the
last fold is the holdout, reported but never used to decide.

Steps, in order:

1. v1: R3 ``lightgbm_G5`` (reused, not refitted)
2. ``filter_leading_zeros``: drop training rows before a series' first sale
3. ``filter_closures``: drop training rows of a store on a day it was closed
4. ``filter_dead_series``: drop training rows of series with no sale in the
   last ``dead_window`` days before the cutoff
5. ``pay_cycle``: days since / to the 15th-and-month-end payday
6. ``rel_promo``: target-date promotions relative to the series' recent mean
7. ``clean_outliers``: cap the known store 39 MEATS 2016-10-07 spike
8. ``quake``: the April 2016 earthquake lies in the last 56 days of history

A separate Ridge comparison (not part of the chain): R3 ``ridge_G5`` versus
``ridge_G5_onehot`` (``dayofweek`` and ``day`` one-hot encoded), both on the
R3 feature set.

Outputs in ``--out``: ``ablation.csv`` (column ``comparison``:
``feature_chain`` or ``ridge_onehot``), ``fold_metrics.csv``,
``fold_deltas.csv``, ``predictions.parquet``, ``rmsle_by_horizon.csv`` and
``final_config.json`` (the kept ``FeatureOptions``; read by
``r4_ablation --r10-dir``).

Usage::

    uv run python -m favorita.experiments.r10_feature_experiments [--data-dir data/raw]
        [--r3-dir artifacts/r3] [--out artifacts/r10] [--quick]
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from favorita.experiments.ablation import TABLE_COLUMNS, TIE, ablation_table, paired_fold_deltas
from favorita.experiments.r1_designs import load_raw
from favorita.experiments.r3_results import (
    HORIZON,
    N_CUTOFFS,
    N_ESTIMATORS,
    N_FOLDS,
    QUICK,
    _fit,
    _last_cutoffs,
    cumulative_features,
    lightgbm_params,
    rmsle_by_horizon,
)
from favorita.experiments.r4_ablation import (
    PRED_COLUMNS,
    RIDGE_NAME,
    V1_NAME,
    _assert_parity,
    _build_direct,
    _check_r3_folds,
    _read_r3,
    _ridge_train_cutoffs,
)
from favorita.features.options import FeatureOptions
from favorita.validation.folds import build_validation_folds

# (step, option field, value): train_filters values are added to the tuple.
STEPS: tuple[tuple[str, str, object], ...] = (
    ("filter_leading_zeros", "train_filters", "leading_zeros"),
    ("filter_closures", "train_filters", "closures"),
    ("filter_dead_series", "train_filters", "dead_series"),
    ("pay_cycle", "pay_cycle", True),
    ("rel_promo", "rel_promo", True),
    ("clean_outliers", "clean_outliers", True),
    ("quake", "quake", True),
)
ONEHOT_COLUMNS = ["dayofweek", "day"]
RIDGE_ONEHOT_NAME = "ridge_G5_onehot"
QUAKE_COLUMN = "quake_in_history_56"


def with_step(options: FeatureOptions, field: str, value) -> FeatureOptions:
    """``options`` with one more switch on."""

    if field == "train_filters":
        if value in options.train_filters:
            return options
        return dataclasses.replace(options, train_filters=(*options.train_filters, value))
    return dataclasses.replace(options, **{field: value})


def _fit_step(data, folds, name, options, n_cutoffs, params, label):
    """Fit LightGBM with ``options`` on every fold (folds inner: one frame in memory at a time)."""

    g5 = set(cumulative_features("G5"))
    preds, rows = [], []
    quake_rows = 0
    for _, fold_row in folds.iterrows():
        train_df, valid_df, columns, seconds = _build_direct(data, fold_row, n_cutoffs, options)
        missing = g5 - set(columns)
        if missing:
            raise RuntimeError(f"design-B frame lacks G5 columns {sorted(missing)}")
        if QUAKE_COLUMN in train_df:
            flagged = int((train_df[QUAKE_COLUMN] == 1).sum())
            quake_rows += flagged
            print(f"quake: fold {int(fold_row['fold_id'])} has {flagged:,} of {len(train_df):,} "
                  f"training rows flagged", flush=True)
        config = {"model_name": name, "model_family": "lightgbm", "params": dict(params)}
        pred, fold_metrics = _fit(
            fold_row, train_df, valid_df, columns, config,
            {"design": "B_direct", "feature_group": "G5+R10", "train_cutoffs": "all",
             "feature_build_seconds": seconds, "step": label},
        )
        preds.append(pred[PRED_COLUMNS])
        rows.append(fold_metrics)
        del train_df, valid_df
        gc.collect()
    if options.quake:
        print(f"quake: {quake_rows:,} training rows flagged across all folds", flush=True)
    fold_rows = pd.concat(rows, ignore_index=True)
    fold_rows["options"] = json.dumps(options.to_dict())
    return pd.concat(preds, ignore_index=True), fold_rows


def _fit_ridge_onehot(data, folds, n_cutoffs, ridge_cutoffs):
    """``ridge_G5_onehot`` on the R3 feature set, with R3's Ridge training cutoffs."""

    preds, rows = [], []
    for _, fold_row in folds.iterrows():
        train_df, valid_df, columns, seconds = _build_direct(data, fold_row, n_cutoffs, FeatureOptions())
        train_df = _last_cutoffs(train_df, ridge_cutoffs)
        config = {"model_name": RIDGE_ONEHOT_NAME, "model_family": "ridge",
                  "params": {"onehot_columns": list(ONEHOT_COLUMNS)}}
        pred, fold_metrics = _fit(
            fold_row, train_df, valid_df, columns, config,
            {"design": "B_direct", "feature_group": "G5",
             "train_cutoffs": "all" if ridge_cutoffs is None else str(ridge_cutoffs),
             "feature_build_seconds": seconds, "step": "ridge one-hot"},
        )
        preds.append(pred[PRED_COLUMNS])
        rows.append(fold_metrics)
        del train_df, valid_df
        gc.collect()
    return pd.concat(preds, ignore_index=True), pd.concat(rows, ignore_index=True)


def run(
    data_dir: str | Path = "data/raw",
    r3_dir: str | Path = "artifacts/r3",
    out: str | Path | None = "artifacts/r10",
    quick: bool = False,
    *,
    data: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Run the R10 feature chain and the Ridge comparison; write the tables to ``out``.

    ``quick`` = 2 folds, 8 training cutoffs, 100 trees (must match the R3
    run). Returns ``ablation``, ``fold_deltas``, ``fold_metrics``,
    ``predictions``, ``rmsle_by_horizon``, ``final_config`` and ``folds``.
    """

    settings = QUICK if quick else {"n_folds": N_FOLDS, "n_cutoffs": N_CUTOFFS, "n_estimators": N_ESTIMATORS}
    n_folds, n_cutoffs, n_estimators = settings["n_folds"], settings["n_cutoffs"], settings["n_estimators"]
    started = time.perf_counter()

    r3_dir = Path(r3_dir)
    r3_metrics, r3_pred, source = _read_r3(r3_dir, n_folds)
    if data is None:
        data = load_raw(Path(data_dir))
    folds = build_validation_folds(data["train"], n_folds=n_folds, horizon_days=HORIZON)
    _check_r3_folds(r3_pred, r3_metrics, folds, n_cutoffs)
    fold_ids = sorted(int(f) for f in folds["fold_id"])
    holdout, selection = fold_ids[-1], tuple(fold_ids[:-1])
    print("Folds (validation windows):")
    print(folds[["fold_id", "train_end", "valid_start", "valid_end"]].to_string(index=False))
    print(f"Selection folds {list(selection)}, holdout fold {holdout}; R3 source {source}", flush=True)

    v1_pred = r3_pred.loc[r3_pred["model_name"] == V1_NAME, PRED_COLUMNS].reset_index(drop=True)
    ridge_pred = r3_pred.loc[r3_pred["model_name"] == RIDGE_NAME, PRED_COLUMNS].reset_index(drop=True)
    _assert_parity(v1_pred, ridge_pred, RIDGE_NAME)
    del r3_pred
    used = r3_metrics["model_family"].eq("baseline") | r3_metrics["model_name"].isin([V1_NAME, RIDGE_NAME])
    metrics = [r3_metrics.loc[used].assign(source="r3")]
    predictions = [v1_pred, ridge_pred]
    table_steps = [("1. v1 (R3 lightgbm_G5)", V1_NAME)]
    params = lightgbm_params(n_estimators)

    def table(steps):
        return ablation_table(
            pd.concat(metrics, ignore_index=True), steps,
            selection_folds=selection, holdout_fold=holdout, tie=TIE,
        )

    current = FeatureOptions()
    for number, (step, field, value) in enumerate(STEPS, start=2):
        candidate = with_step(current, field, value)
        label = f"{number}. {step}"
        name = f"r10_{step}"
        print(f"\n--- {label}: {candidate}", flush=True)
        step_pred, fold_rows = _fit_step(data, folds, name, candidate, n_cutoffs, params, label)
        _assert_parity(v1_pred, step_pred, name)
        predictions.append(step_pred)
        metrics.append(fold_rows.assign(source="r10"))
        table_steps.append((label, name))
        row = table(table_steps).iloc[-1]
        kept = bool(row["kept"])
        print(
            f"==> {label}: selection mean (folds {list(selection)}) {row['rmsle_selection_mean']:.4f}, "
            f"delta vs previous kept {row['delta_vs_previous_kept']:+.4f} -> {'kept' if kept else 'not kept'}; "
            f"holdout fold {holdout} {row['rmsle_holdout']:.4f} (reported, not used)",
            flush=True,
        )
        if kept:
            current = candidate
        gc.collect()

    print("\n--- Ridge comparison: ridge_G5 (R3) vs ridge_G5_onehot", flush=True)
    onehot_pred, onehot_rows = _fit_ridge_onehot(data, folds, n_cutoffs, _ridge_train_cutoffs(r3_metrics))
    _assert_parity(v1_pred, onehot_pred, RIDGE_ONEHOT_NAME)
    predictions.append(onehot_pred)
    metrics.append(onehot_rows.assign(source="r10"))

    fold_metrics = pd.concat(metrics, ignore_index=True)
    chain = table(table_steps).assign(comparison="feature_chain")
    ridge_steps = [("ridge: G5 (R3)", RIDGE_NAME), ("ridge: G5 one-hot dayofweek, day", RIDGE_ONEHOT_NAME)]
    ridge = table(ridge_steps).assign(comparison="ridge_onehot")
    ablation = pd.concat([chain, ridge], ignore_index=True)
    baseline_means = fold_metrics.loc[fold_metrics["model_family"] == "baseline"].groupby("model_name")["rmsle"].mean()
    ablation["best_baseline"] = baseline_means.idxmin() if len(baseline_means) else np.nan
    ablation["validation_window"] = f"{folds['valid_start'].min().date()} -> {folds['valid_end'].max().date()}"
    for key, value in source.items():
        ablation[key] = value
    fold_deltas = pd.concat(
        [
            paired_fold_deltas(fold_metrics, chain).assign(comparison="feature_chain"),
            paired_fold_deltas(fold_metrics, ridge).assign(comparison="ridge_onehot"),
        ],
        ignore_index=True,
    )

    prediction_table = pd.concat(predictions, ignore_index=True)
    prediction_table["family"] = prediction_table["family"].astype(str)
    by_horizon = rmsle_by_horizon(prediction_table)
    final_config = current.to_dict()

    if out is not None:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        ablation.to_csv(out_dir / "ablation.csv", index=False)
        fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
        fold_deltas.to_csv(out_dir / "fold_deltas.csv", index=False)
        prediction_table.to_parquet(out_dir / "predictions.parquet", index=False)
        by_horizon.to_csv(out_dir / "rmsle_by_horizon.csv")
        (out_dir / "final_config.json").write_text(json.dumps(final_config, indent=2))

    window = ablation["validation_window"].iloc[0]
    print(
        f"\nR10 feature experiments ({len(folds)} folds x {HORIZON} days, {window}; holdout fold {holdout}, "
        f"selection folds {list(selection)}; v1 = R3 {V1_NAME}; tie {TIE}; R3 source {source['r3_predictions_mtime']}):"
    )
    shown = [c for c in TABLE_COLUMNS if c not in ("selection_folds", "holdout_fold")]
    with pd.option_context("display.width", 220, "display.precision", 4):
        print(chain[shown].to_string(index=False))
        print("\nRidge comparison (separate from the chain):")
        print(ridge[shown].to_string(index=False))
    print(f"\nFinal feature options: {current}")
    where = Path(out).resolve() if out is not None else "(not written)"
    print(f"Outputs in {where}; total {time.perf_counter() - started:.0f}s", flush=True)
    return {
        "ablation": ablation,
        "fold_deltas": fold_deltas,
        "fold_metrics": fold_metrics,
        "predictions": prediction_table,
        "rmsle_by_horizon": by_horizon,
        "final_config": final_config,
        "folds": folds,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/raw", help="raw Kaggle CSVs, relative to the cwd")
    parser.add_argument("--r3-dir", default="artifacts/r3", help="R3 outputs (predictions.parquet, fold_metrics.csv)")
    parser.add_argument("--out", default="artifacts/r10")
    parser.add_argument("--quick", action="store_true", help="smoke run: 2 folds, 8 cutoffs, 100 trees")
    args = parser.parse_args(argv)
    run(args.data_dir, args.r3_dir, args.out, args.quick)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
