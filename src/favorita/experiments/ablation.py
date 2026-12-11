"""Ablation tables shared by the R4 and R10 runners.

Every keep/drop decision uses the *selection* folds only (folds 1..4 on the
full run); the *holdout* fold (the last one) is reported next to it but never
changes a decision. A step is kept when its selection-fold mean RMSLE is lower
than the previous kept step's by more than ``tie``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

TIE = 0.002
TABLE_COLUMNS = [
    "step", "model_name", "rmsle_mean", "rmsle_selection_mean", "rmsle_std", "rmsle_min", "rmsle_max",
    "rmsle_holdout", "delta_vs_v1", "delta_vs_best_baseline", "delta_vs_previous_kept", "kept",
    "selection_folds", "holdout_fold",
]
DELTA_COLUMNS = [
    "step", "model_name", "previous_kept_model", "fold_id", "rmsle", "rmsle_previous", "delta", "is_selection_fold",
]


def _fold_series(fold_metrics: pd.DataFrame, name: str) -> pd.Series:
    """RMSLE of one model indexed by fold id; one row per fold."""

    rows = fold_metrics.loc[fold_metrics["model_name"] == name]
    series = pd.Series(rows["rmsle"].astype(float).to_numpy(), index=rows["fold_id"].astype(int).to_numpy())
    if series.index.has_duplicates:
        raise ValueError(f"model {name!r} has more than one row for a fold")
    return series.sort_index()


def _best_baseline(fold_metrics: pd.DataFrame) -> float:
    if "model_family" not in fold_metrics:
        return np.nan
    baselines = fold_metrics.loc[fold_metrics["model_family"] == "baseline"]
    if baselines.empty:
        return np.nan
    return float(baselines.groupby("model_name")["rmsle"].mean().min())


def ablation_table(
    fold_metrics: pd.DataFrame,
    steps: Sequence[tuple[str, str]],
    *,
    selection_folds: Iterable[int],
    holdout_fold: int,
    tie: float = TIE,
    reference: Sequence[tuple[str, str]] = (),
    v1: str | None = None,
) -> pd.DataFrame:
    """One row per step: RMSLE over all folds, on the selection folds and on the holdout fold.

    ``fold_metrics`` has columns ``model_name, fold_id, rmsle`` (and
    optionally ``model_family``). ``steps`` is the ordered ``(label,
    model_name)`` chain; its first step is the anchor and always kept. Step
    *i* is kept iff its selection-fold mean is lower than the previous kept
    step's selection-fold mean by more than ``tie``; the holdout fold never
    vetoes nor rescues a step. ``delta_vs_previous_kept`` is the difference of
    selection means.

    ``reference`` rows (e.g. design A) come first, for comparison only: never
    kept and never the previous kept step. ``delta_vs_v1`` is against ``v1``
    (default: the anchor's model); ``delta_vs_best_baseline`` is against the
    lowest mean among ``model_family == "baseline"`` (NaN when there is none).
    """

    selection = tuple(sorted(int(f) for f in selection_folds))
    if not selection:
        raise ValueError("selection_folds is empty")
    holdout_fold = int(holdout_fold)
    if holdout_fold in selection:
        raise ValueError(f"holdout fold {holdout_fold} is also a selection fold")
    if not steps:
        raise ValueError("steps is empty")
    known = set(fold_metrics["model_name"])
    v1 = steps[0][1] if v1 is None else v1
    if v1 not in known:
        raise KeyError(f"v1 model {v1!r} not in fold_metrics")
    v1_mean = float(_fold_series(fold_metrics, v1).mean())
    best_baseline = _best_baseline(fold_metrics)

    rows, previous = [], None
    labelled = [(label, name, True) for label, name in reference] + [(label, name, False) for label, name in steps]
    for label, name, is_reference in labelled:
        if name not in known:
            raise KeyError(f"step {label!r}: model {name!r} not in fold_metrics")
        values = _fold_series(fold_metrics, name)
        missing = [f for f in selection if f not in values.index]
        if missing:
            raise ValueError(f"model {name!r} has no RMSLE for selection folds {missing}")
        selection_mean = float(values.loc[list(selection)].mean())
        holdout_value = float(values.loc[holdout_fold]) if holdout_fold in values.index else np.nan
        mean = float(values.mean())

        if is_reference:
            kept, delta_previous = False, np.nan
        elif previous is None:
            kept, delta_previous = True, np.nan
        else:
            delta_previous = selection_mean - previous["rmsle_selection_mean"]
            kept = selection_mean < previous["rmsle_selection_mean"] - tie
        row = {
            "step": label,
            "model_name": name,
            "rmsle_mean": mean,
            "rmsle_selection_mean": selection_mean,
            "rmsle_std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "rmsle_min": float(values.min()),
            "rmsle_max": float(values.max()),
            "rmsle_holdout": holdout_value,
            "delta_vs_v1": mean - v1_mean,
            "delta_vs_best_baseline": mean - best_baseline,
            "delta_vs_previous_kept": delta_previous,
            "kept": bool(kept),
            "selection_folds": " ".join(str(f) for f in selection),
            "holdout_fold": holdout_fold,
        }
        rows.append(row)
        if kept:
            previous = row
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def _parse_folds(value) -> tuple[int, ...]:
    if isinstance(value, str):
        return tuple(int(f) for f in value.split())
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    return tuple(int(f) for f in value)


def paired_fold_deltas(
    fold_metrics: pd.DataFrame,
    table: pd.DataFrame,
    selection_folds: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Per-fold RMSLE of each chain step against the kept step it was compared with.

    One row per (step, fold) for every chain step after the anchor;
    ``delta = rmsle - rmsle_previous`` (negative = better). Reference rows
    (those before the anchor, i.e. before the first kept row) and the anchor
    have no rows. ``selection_folds`` defaults to the table's
    ``selection_folds`` column.
    """

    if selection_folds is None:
        if "selection_folds" not in table or table.empty:
            raise ValueError("selection_folds not given and not in the table")
        selection = set(_parse_folds(table["selection_folds"].iloc[0]))
    else:
        selection = {int(f) for f in selection_folds}

    rows, previous = [], None
    for row in table.itertuples(index=False):
        kept = bool(row.kept)
        if previous is None:
            if kept:  # the anchor; rows before it are reference rows
                previous = row.model_name
            continue
        current = _fold_series(fold_metrics, row.model_name)
        before = _fold_series(fold_metrics, previous)
        for fold_id in current.index.intersection(before.index):
            rows.append(
                {
                    "step": row.step,
                    "model_name": row.model_name,
                    "previous_kept_model": previous,
                    "fold_id": int(fold_id),
                    "rmsle": float(current.loc[fold_id]),
                    "rmsle_previous": float(before.loc[fold_id]),
                    "delta": float(current.loc[fold_id] - before.loc[fold_id]),
                    "is_selection_fold": int(fold_id) in selection,
                }
            )
        if kept:
            previous = row.model_name
    return pd.DataFrame(rows, columns=DELTA_COLUMNS)
