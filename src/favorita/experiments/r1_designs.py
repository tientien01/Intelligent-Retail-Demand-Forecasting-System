"""R1: compare design A (long lags) and design B (cutoff-anchored direct).

Runs every registered baseline and LightGBM with each design on the same
rolling-origin folds (16-day horizon), then writes:

- ``fold_metrics.csv``: one row per model and fold
- ``predictions.parquet``: every validation prediction, with ``horizon_day``
- ``summary.csv``: mean RMSLE, std across folds, delta vs the best baseline
- ``rmsle_by_horizon.csv``: RMSLE per model and horizon day (folds pooled)

Usage::

    uv run python -m favorita.experiments.r1_designs [--data-dir data/raw]
        [--out artifacts/r1] [--folds 5] [--n-cutoffs 52] [--quick]
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from favorita.config import HORIZON
from favorita.evaluation.metrics import calculate_rmsle
from favorita.features.presets import build_fold_dataset
from favorita.pipeline import run_model_across_folds
from favorita.validation.folds import build_validation_folds

BASELINES = {
    "global_mean": {},
    "naive": {},
    "lag_7": {"lag_days": 7},
    "lag_14": {"lag_days": 14},
    "lag_28": {"lag_days": 28},
    "seasonal_average": {"seasonal_window": 4},
    "store_family_mean": {},
    "log_weekday_profile": {},
}
DESIGN_LABELS = {"long_lag": "lightgbm_A_long_lag", "direct": "lightgbm_B_direct"}


def load_raw(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Read the Kaggle CSVs needed for validation (test.csv is not used)."""

    train = pd.read_csv(
        data_dir / "train.csv",
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "sales": "float64", "onpromotion": "float32"},
    )
    return {
        "train": train,
        "stores": pd.read_csv(data_dir / "stores.csv"),
        "holidays": pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"]),
        "oil": pd.read_csv(data_dir / "oil.csv", parse_dates=["date"]),
        "transactions": pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"]),
    }


def run_baselines(train: pd.DataFrame, folds: pd.DataFrame):
    predictions, metrics = [], []
    for name, params in BASELINES.items():
        config = {
            "model_name": name,
            "model_family": "baseline",
            "params": {"target_col": "sales", **params},
        }
        pred, fold_metrics = run_model_across_folds(train, folds, ["onpromotion"], "sales", config)
        predictions.append(pred)
        metrics.append(fold_metrics)
    return predictions, metrics


def run_design(data: dict, folds: pd.DataFrame, design: str, n_cutoffs: int, lgbm_params: dict):
    """LightGBM on one design; each fold's tables are built inside the fold loop."""

    cache: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    build_seconds: list[float] = []

    def build(fold_row):
        start = time.perf_counter()
        train_df, valid_df, columns = build_fold_dataset(
            data["train"],
            fold_row,
            design=design,
            n_cutoffs=n_cutoffs,
            step_days=7,
            horizon=HORIZON,
            stores_df=data["stores"],
            holidays_df=data["holidays"],
            oil_df=data["oil"],
            transactions_df=data["transactions"],
        )
        build_seconds.append(time.perf_counter() - start)
        print(
            f"[{design}] fold {int(fold_row['fold_id'])}: train {len(train_df):,} rows, "
            f"valid {len(valid_df):,} rows, {len(columns)} features, built in {build_seconds[-1]:.1f}s"
        )
        return train_df, valid_df, columns

    # Feature columns are needed before the fold loop starts: build fold 1 first.
    first = folds.iloc[0]
    train_df, valid_df, feature_columns = build(first)
    cache[int(first["fold_id"])] = (train_df, valid_df)
    del train_df, valid_df

    def fold_data_fn(fold_row):
        fold_id = int(fold_row["fold_id"])
        if fold_id in cache:
            return cache.pop(fold_id)
        train_df, valid_df, columns = build(fold_row)
        if columns != feature_columns:
            raise RuntimeError(f"fold {fold_id} has different feature columns")
        return train_df, valid_df

    config = {"model_name": DESIGN_LABELS[design], "model_family": "lightgbm", "params": dict(lgbm_params)}
    predictions, metrics = run_model_across_folds(
        None, folds, feature_columns, "sales", config, fold_data_fn=fold_data_fn
    )
    metrics["feature_build_seconds"] = build_seconds
    metrics["n_features"] = len(feature_columns)
    gc.collect()
    return predictions, metrics


def summarise(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_metrics.groupby("model_name", sort=False)["rmsle"]
        .agg(rmsle_mean="mean", rmsle_std="std", n_folds="count")
        .reset_index()
    )
    is_baseline = summary["model_name"].isin(BASELINES)
    best = summary.loc[is_baseline].sort_values("rmsle_mean").iloc[0]
    summary["best_baseline"] = best["model_name"]
    summary["delta_vs_best_baseline"] = summary["rmsle_mean"] - best["rmsle_mean"]
    return summary.sort_values("rmsle_mean").reset_index(drop=True)


def rmsle_by_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    table = (
        predictions.groupby(["model_name", "horizon_day"])
        .apply(lambda g: calculate_rmsle(g["y_true"].to_numpy(), g["y_pred_clipped"].to_numpy()))
        .rename("rmsle")
        .reset_index()
    )
    return table.pivot(index="horizon_day", columns="model_name", values="rmsle")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/raw", help="raw Kaggle CSVs, relative to the cwd")
    parser.add_argument("--out", default="artifacts/r1")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-cutoffs", type=int, default=52)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--quick", action="store_true", help="smoke run: 2 folds, 8 cutoffs, 100 trees")
    args = parser.parse_args(argv)
    if args.quick:
        args.folds, args.n_cutoffs, args.n_estimators = 2, 8, 100

    started = time.perf_counter()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_raw(Path(args.data_dir))
    folds = build_validation_folds(data["train"], n_folds=args.folds, horizon_days=HORIZON)
    print("Folds (validation windows):")
    print(folds[["fold_id", "train_end", "valid_start", "valid_end"]].to_string(index=False))

    lgbm_params = {
        "n_estimators": args.n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "n_jobs": 8,
        "log_target": True,
        "verbose": -1,
    }

    predictions, metrics = run_baselines(data["train"], folds)
    for design in ("long_lag", "direct"):
        pred, fold_metrics = run_design(data, folds, design, args.n_cutoffs, lgbm_params)
        predictions.append(pred)
        metrics.append(fold_metrics)
        gc.collect()

    fold_metrics = pd.concat(metrics, ignore_index=True)
    prediction_table = pd.concat(predictions, ignore_index=True)
    summary = summarise(fold_metrics)
    by_horizon = rmsle_by_horizon(prediction_table)

    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    prediction_table.to_parquet(out_dir / "predictions.parquet", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    by_horizon.to_csv(out_dir / "rmsle_by_horizon.csv")

    window = f"{folds['valid_start'].min().date()} -> {folds['valid_end'].max().date()}"
    print(f"\nSummary ({len(folds)} folds x {HORIZON} days, {window}; n_cutoffs={args.n_cutoffs}, "
          f"n_estimators={args.n_estimators}):")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(summary.to_string(index=False))
        print("\nRMSLE by horizon day (folds pooled):")
        shown = [summary.loc[0, "best_baseline"], *DESIGN_LABELS.values()]
        print(by_horizon[[c for c in shown if c in by_horizon.columns]].round(4).to_string())
    print(f"\nOutputs in {out_dir.resolve()}; total {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
