"""R3: honest results table on leakage-free features.

Runs, on the same rolling-origin folds (16-day horizon):

- the 8 baselines on raw date slices;
- LightGBM and Ridge on design B (cutoff-anchored direct features), once per
  cumulative feature group G1..G5 (``lightgbm_G1``.. / ``ridge_G1``..);
- LightGBM on design A (long lags) with all its features
  (``lightgbm_A_long_lag``).

Each fold's design-B table is built once and every (model, group) uses a
column subset of it. Outputs in ``--out``:

- ``fold_metrics.csv``: one row per model and fold
- ``summary.csv``: mean, std (ddof=1), min and max RMSLE across folds, and the
  change vs the best baseline (absolute and %)
- ``rmsle_by_horizon.csv``: RMSLE per horizon day 1..16 (folds pooled), one
  column per model
- ``predictions.parquet``: every validation prediction, with ``horizon_day``

Usage::

    uv run python -m favorita.experiments.r3_results [--data-dir data/raw]
        [--out artifacts/r3] [--quick]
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
from favorita.experiments.r1_designs import BASELINES, load_raw, run_baselines
from favorita.features.presets import build_fold_dataset
from favorita.pipeline import add_horizon_day, run_fold
from favorita.validation.folds import build_validation_folds

N_FOLDS = 5
N_CUTOFFS = 52
STEP_DAYS = 7
N_ESTIMATORS = 500
QUICK = {"n_folds": 2, "n_cutoffs": 8, "n_estimators": 100}

_CALENDAR = [
    "year", "month", "day", "dayofweek", "dayofyear", "weekofyear", "is_weekend", "is_payday",
    "sin_dayofweek", "cos_dayofweek", "sin_month", "cos_month", "sin_dayofyear", "cos_dayofyear",
]
_WINDOWS = (7, 14, 28, 56)

# Design-B columns each group adds; cumulative_features() stacks them.
FEATURE_GROUPS: dict[str, list[str]] = {
    # Calendar: series identity, horizon and date parts (all known in advance).
    "G1": ["store_nbr", "family", "h", *_CALENDAR],
    # Sales levels as of the cutoff.
    "G2": ["sales_last", *[f"sales_mean_{w}" for w in _WINDOWS], *[f"sales_std_{w}" for w in _WINDOWS]],
    # Weekday profile and intermittency.
    "G3": ["sales_dow_mean_4w", *[f"sales_zero_rate_{w}" for w in _WINDOWS], "sales_days_since_sale"],
    # External: holidays, oil, transactions, store metadata.
    "G4": [
        "is_national_holiday", "is_regional_holiday", "is_local_holiday", "is_holiday", "is_event",
        "days_to_holiday", "oil_last", "oil_mean_28", "transactions_mean_7", "transactions_mean_28",
        "city", "state", "type", "cluster",
    ],
    # Promotions (known in advance for the forecast window).
    "G5": ["onpromotion", "holiday_x_onpromotion"],
}
MODEL_FAMILIES = ("lightgbm", "ridge")
DESIGN_A_NAME = "lightgbm_A_long_lag"


def cumulative_features(group: str) -> list[str]:
    """Columns of G1 up to and including ``group``; unknown group -> KeyError."""

    if group not in FEATURE_GROUPS:
        raise KeyError(group)
    columns: list[str] = []
    for name, added in FEATURE_GROUPS.items():
        columns += added
        if name == group:
            return columns
    raise KeyError(group)  # unreachable


def lightgbm_params(n_estimators: int = N_ESTIMATORS) -> dict:
    """R1 LightGBM settings; the adapter adds deterministic=True, force_row_wise=True."""

    return {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "n_jobs": 8,
        "log_target": True,
        "verbose": -1,
    }


def summarise(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per model: RMSLE mean/std/min/max across folds and delta vs the best baseline.

    The best baseline is the lowest mean among ``model_family == "baseline"``.
    Optional descriptive columns (``model_family``, ``feature_group``,
    ``n_features``, ``train_cutoffs``) are carried through when present.
    """

    grouped = fold_metrics.groupby("model_name", sort=False)
    summary = grouped["rmsle"].agg(
        rmsle_mean="mean", rmsle_std="std", rmsle_min="min", rmsle_max="max", n_folds="count"
    )
    extras = [c for c in ("model_family", "feature_group", "n_features", "train_cutoffs") if c in fold_metrics]
    if extras:
        summary = summary.join(grouped[extras].first())
    summary = summary.reset_index()

    families = grouped["model_family"].first()
    baselines = families[families == "baseline"].index
    if len(baselines) == 0:
        raise ValueError("fold_metrics has no model_family == 'baseline' row")
    best = summary.loc[summary["model_name"].isin(baselines)].sort_values("rmsle_mean").iloc[0]
    summary["best_baseline"] = best["model_name"]
    summary["delta_vs_best_baseline"] = summary["rmsle_mean"] - best["rmsle_mean"]
    summary["delta_pct_vs_best_baseline"] = summary["delta_vs_best_baseline"] / best["rmsle_mean"] * 100
    return summary.sort_values("rmsle_mean", kind="stable").reset_index(drop=True)


def rmsle_by_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    """RMSLE of ``y_pred_clipped`` per horizon day (rows) and model (columns), folds pooled."""

    rows = [
        {
            "model_name": model_name,
            "horizon_day": int(day),
            "rmsle": calculate_rmsle(group["y_true"].to_numpy(dtype=float), group["y_pred_clipped"].to_numpy(dtype=float)),
        }
        for (model_name, day), group in predictions.groupby(["model_name", "horizon_day"], sort=True)
    ]
    table = pd.DataFrame(rows).pivot(index="horizon_day", columns="model_name", values="rmsle")
    table.columns.name = None
    table.index.name = "horizon_day"
    return table


def _build(data: dict, fold_row, design: str, n_cutoffs: int):
    start = time.perf_counter()
    train_df, valid_df, columns = build_fold_dataset(
        data["train"],
        fold_row,
        design=design,
        n_cutoffs=n_cutoffs,
        step_days=STEP_DAYS,
        horizon=HORIZON,
        stores_df=data["stores"],
        holidays_df=data["holidays"],
        oil_df=data["oil"],
        transactions_df=data["transactions"],
    )
    seconds = time.perf_counter() - start
    print(
        f"[{design}] fold {int(fold_row['fold_id'])}: train {len(train_df):,} rows, "
        f"valid {len(valid_df):,} rows, {len(columns)} features, built in {seconds:.1f}s",
        flush=True,
    )
    return train_df, valid_df, columns, seconds


def _last_cutoffs(train_df: pd.DataFrame, n: int | None) -> pd.DataFrame:
    """Rows of the ``n`` most recent training cutoffs (all rows when ``n`` is None)."""

    if n is None:
        return train_df
    keep = np.sort(train_df["cutoff"].unique())[-n:]
    return train_df.loc[train_df["cutoff"].isin(keep)]


def _fit(fold_row, train_df, valid_df, columns, config, extra: dict):
    fold_id = int(fold_row["fold_id"])
    _, pred, metrics = run_fold(fold_id, train_df, valid_df, columns, "sales", config)
    add_horizon_day(pred, fold_row["train_end"])
    for key, value in extra.items():
        metrics[key] = value
    metrics["n_features"] = len(columns)
    metrics["n_train_rows"] = len(train_df)
    print(
        f"{config['model_name']:<22} fold {fold_id}: RMSLE {metrics['rmsle'].iloc[0]:.4f} "
        f"({metrics['runtime_seconds'].iloc[0]:.1f}s, {len(train_df):,} train rows)",
        flush=True,
    )
    return pred, metrics


def run(
    data_dir: str | Path = "data/raw",
    out: str | Path | None = "artifacts/r3",
    quick: bool = False,
    *,
    n_folds: int | None = None,
    n_cutoffs: int | None = None,
    n_estimators: int | None = None,
    ridge_train_cutoffs: int | None = None,
    data: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the R3 comparison and write its tables to ``out`` (skipped when ``out`` is None).

    ``quick`` = 2 folds, 8 training cutoffs, 100 trees (smoke run).
    ``ridge_train_cutoffs`` keeps only the most recent training cutoffs for
    Ridge (None = all, the same rows as LightGBM). ``data`` is the output of
    ``load_raw`` when the caller already holds it (``data_dir`` is then unused).
    Returns ``fold_metrics``, ``summary``, ``rmsle_by_horizon``,
    ``predictions`` and ``folds``.
    """

    defaults = QUICK if quick else {"n_folds": N_FOLDS, "n_cutoffs": N_CUTOFFS, "n_estimators": N_ESTIMATORS}
    n_folds = n_folds or defaults["n_folds"]
    n_cutoffs = n_cutoffs or defaults["n_cutoffs"]
    n_estimators = n_estimators or defaults["n_estimators"]
    started = time.perf_counter()

    if data is None:
        data = load_raw(Path(data_dir))
    folds = build_validation_folds(data["train"], n_folds=n_folds, horizon_days=HORIZON)
    print("Folds (validation windows):")
    print(folds[["fold_id", "train_end", "valid_start", "valid_end"]].to_string(index=False), flush=True)

    predictions, metrics = run_baselines(data["train"], folds)
    for baseline_metrics in metrics:
        baseline_metrics["design"] = "raw"

    lgbm = lightgbm_params(n_estimators)
    ridge_cutoffs_label = "all" if ridge_train_cutoffs is None else str(ridge_train_cutoffs)
    for _, fold_row in folds.iterrows():
        # Design B: build once, fit every (model, group) on a column subset.
        train_df, valid_df, columns_b, build_seconds = _build(data, fold_row, "direct", n_cutoffs)
        missing = set(cumulative_features("G5")) ^ set(columns_b)
        if missing:
            raise RuntimeError(f"FEATURE_GROUPS out of sync with design B columns: {sorted(missing)}")
        ridge_train_df = _last_cutoffs(train_df, ridge_train_cutoffs)
        for group in FEATURE_GROUPS:
            group_set = set(cumulative_features(group))
            columns = [c for c in columns_b if c in group_set]  # keep the builder's column order
            for family in MODEL_FAMILIES:
                is_ridge = family == "ridge"
                config = {
                    "model_name": f"{family}_{group}",
                    "model_family": family,
                    "params": {} if is_ridge else dict(lgbm),
                }
                pred, fold_metrics = _fit(
                    fold_row,
                    ridge_train_df if is_ridge else train_df,
                    valid_df,
                    columns,
                    config,
                    {
                        "feature_group": group,
                        "design": "B_direct",
                        "train_cutoffs": ridge_cutoffs_label if is_ridge else "all",
                        "feature_build_seconds": build_seconds,
                    },
                )
                predictions.append(pred)
                metrics.append(fold_metrics)
                gc.collect()
        del train_df, valid_df, ridge_train_df
        gc.collect()

        # Design A: one LightGBM row with all its features.
        train_df, valid_df, columns_a, build_seconds = _build(data, fold_row, "long_lag", n_cutoffs)
        config = {"model_name": DESIGN_A_NAME, "model_family": "lightgbm", "params": dict(lgbm)}
        pred, fold_metrics = _fit(
            fold_row,
            train_df,
            valid_df,
            columns_a,
            config,
            {"feature_group": "all", "design": "A_long_lag", "train_cutoffs": "all",
             "feature_build_seconds": build_seconds},
        )
        predictions.append(pred)
        metrics.append(fold_metrics)
        del train_df, valid_df
        gc.collect()

    fold_metrics = pd.concat(metrics, ignore_index=True)
    rows_per_fold = fold_metrics.groupby("fold_id")["row_count"].nunique()
    if rows_per_fold.max() != 1:
        raise RuntimeError(
            "Models were scored on different validation rows: "
            f"{fold_metrics.groupby(['fold_id', 'model_name'])['row_count'].first().to_dict()}"
        )
    fold_metrics["n_cutoffs"] = n_cutoffs
    fold_metrics["n_estimators"] = np.where(fold_metrics["model_family"] == "lightgbm", n_estimators, np.nan)
    prediction_table = pd.concat(predictions, ignore_index=True)
    summary = summarise(fold_metrics)
    by_horizon = rmsle_by_horizon(prediction_table)

    if out is not None:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
        summary.to_csv(out_dir / "summary.csv", index=False)
        by_horizon.to_csv(out_dir / "rmsle_by_horizon.csv")
        prediction_table.to_parquet(out_dir / "predictions.parquet", index=False)

    window = f"{folds['valid_start'].min().date()} -> {folds['valid_end'].max().date()}"
    print(
        f"\nSummary ({len(folds)} folds x {HORIZON} days, {window}; n_cutoffs={n_cutoffs}, "
        f"n_estimators={n_estimators}, ridge training cutoffs={ridge_cutoffs_label}):"
    )
    shown = ["model_name", "rmsle_mean", "rmsle_std", "rmsle_min", "rmsle_max",
             "delta_vs_best_baseline", "delta_pct_vs_best_baseline"]
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(summary[shown].to_string(index=False))
    where = Path(out).resolve() if out is not None else "(not written)"
    print(f"\nOutputs in {where}; total {time.perf_counter() - started:.0f}s", flush=True)
    return {
        "fold_metrics": fold_metrics,
        "summary": summary,
        "rmsle_by_horizon": by_horizon,
        "predictions": prediction_table,
        "folds": folds,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/raw", help="raw Kaggle CSVs, relative to the cwd")
    parser.add_argument("--out", default="artifacts/r3")
    parser.add_argument("--quick", action="store_true", help="smoke run: 2 folds, 8 cutoffs, 100 trees")
    parser.add_argument(
        "--ridge-train-cutoffs", type=int, default=None,
        help="Ridge only: keep the N most recent training cutoffs (default: all)",
    )
    args = parser.parse_args(argv)
    run(args.data_dir, args.out, args.quick, ridge_train_cutoffs=args.ridge_train_cutoffs)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
