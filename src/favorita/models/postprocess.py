"""Post-processing of saved validation predictions (R4 steps 2 and 5).

Prediction tables have the R3 schema: ``fold_id, model_name, date,
store_nbr, family, y_true, y_pred, y_pred_clipped, horizon_day``; the key of
a row is ``(fold_id, date, store_nbr, family)``. Nothing here retrains a
model.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from favorita.evaluation.metrics import calculate_rmsle

KEY = ["fold_id", "date", "store_nbr", "family"]
SERIES = ["store_nbr", "family"]


def _series_index(frame: pd.DataFrame) -> pd.MultiIndex:
    """(store_nbr, family) as plain int / str so dtypes of both tables agree."""

    return pd.MultiIndex.from_arrays(
        [frame["store_nbr"].astype("int64").to_numpy(), frame["family"].astype(str).to_numpy()],
        names=SERIES,
    )


def zero_recent_sales(
    predictions: pd.DataFrame,
    sales_df: pd.DataFrame,
    train_end,
    n_days: int,
    model_name: str | None = None,
) -> pd.DataFrame:
    """Predict exactly 0 for series whose last ``n_days`` before the cutoff are all zero.

    A series is zeroed when it has at least one row of ``sales_df`` in
    ``(train_end - n_days, train_end]`` and every such row has ``sales == 0``.
    Only rows with ``date <= train_end`` are read, so the rule is cutoff-safe.
    Returns a copy; ``model_name`` replaces the column when given.
    """

    if n_days < 1:
        raise ValueError(f"n_days must be >= 1, got {n_days}")
    train_end = pd.Timestamp(train_end)
    dates = pd.to_datetime(sales_df["date"])
    window = sales_df.loc[(dates > train_end - pd.Timedelta(days=n_days)) & (dates <= train_end)]

    all_zero = (window["sales"] == 0).groupby(_series_index(window)).all()
    zeroed = all_zero.index[all_zero.to_numpy()]

    out = predictions.copy()
    mask = _series_index(out).isin(zeroed)
    out.loc[mask, "y_pred"] = 0.0
    out.loc[mask, "y_pred_clipped"] = 0.0
    if model_name is not None:
        out["model_name"] = model_name
    return out


def _fold_rmsle(frame: pd.DataFrame) -> float:
    return float(calculate_rmsle(frame["y_true"].to_numpy(dtype=float), frame["y_pred_clipped"].to_numpy(dtype=float)))


def choose_zero_window(
    predictions: pd.DataFrame,
    sales_df: pd.DataFrame,
    folds: pd.DataFrame,
    candidates: Iterable[int] = (7, 14, 28, 56),
    selection_folds: Iterable[int] = (1, 2, 3, 4),
) -> int:
    """Window N with the lowest mean per-fold RMSLE over ``selection_folds``.

    The rule is applied per fold with that fold's ``train_end``. Folds outside
    ``selection_folds`` are never read; ties go to the smaller window.
    """

    selection = [int(f) for f in selection_folds]
    fold_rows = folds.set_index(folds["fold_id"].astype(int))
    missing = [f for f in selection if f not in fold_rows.index]
    if missing:
        raise ValueError(f"selection folds not in folds table: {missing}")

    best_n, best_score = None, np.inf
    for n_days in sorted(int(c) for c in candidates):
        scores = []
        for fold_id in selection:
            fold_pred = predictions.loc[predictions["fold_id"].astype(int) == fold_id]
            if fold_pred.empty:
                raise ValueError(f"no predictions for selection fold {fold_id}")
            adjusted = zero_recent_sales(fold_pred, sales_df, fold_rows.loc[fold_id, "train_end"], n_days)
            scores.append(_fold_rmsle(adjusted))
        score = float(np.mean(scores))
        if score < best_score:
            best_n, best_score = n_days, score
    if best_n is None:
        raise ValueError("candidates is empty")
    return best_n


def _keyed(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    keyed = frame.copy()
    keyed["date"] = pd.to_datetime(keyed["date"])
    keyed["fold_id"] = keyed["fold_id"].astype("int64")
    keyed["store_nbr"] = keyed["store_nbr"].astype("int64")
    keyed["family"] = keyed["family"].astype(str)
    if keyed.duplicated(KEY).any():
        raise ValueError(f"{label} has duplicated keys {KEY}")
    return keyed.set_index(KEY)


def log_average(
    a: pd.DataFrame,
    b: pd.DataFrame,
    weight: float = 0.5,
    model_name: str = "ensemble",
) -> pd.DataFrame:
    """``expm1(w * log1p(a) + (1 - w) * log1p(b))`` on clipped predictions, aligned by key.

    Raises ValueError when the key sets differ, a key is duplicated, ``y_true``
    disagrees on a key, or ``weight`` is outside [0, 1].
    """

    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    left, right = _keyed(a, "a"), _keyed(b, "b")
    if len(left) != len(right) or not left.index.isin(right.index).all():
        raise ValueError("a and b have different key sets")
    right = right.reindex(left.index)
    if not np.allclose(left["y_true"].to_numpy(dtype=float), right["y_true"].to_numpy(dtype=float), rtol=0, atol=1e-9):
        raise ValueError("y_true differs between a and b on some keys")

    pa = np.clip(left["y_pred_clipped"].to_numpy(dtype=float), 0, None)
    pb = np.clip(right["y_pred_clipped"].to_numpy(dtype=float), 0, None)
    blended = np.expm1(weight * np.log1p(pa) + (1 - weight) * np.log1p(pb))

    out = left.reset_index()
    out["model_name"] = model_name
    out["y_pred"] = blended
    out["y_pred_clipped"] = blended
    columns = ["fold_id", "model_name", "date", "store_nbr", "family", "y_true", "y_pred", "y_pred_clipped"]
    if "horizon_day" in out:
        columns.append("horizon_day")
    return out[columns]


ENSEMBLE_WEIGHTS = tuple(round(0.1 * i, 10) for i in range(11))


def choose_ensemble_weight(
    a: pd.DataFrame,
    b: pd.DataFrame,
    candidates: Iterable[float] = ENSEMBLE_WEIGHTS,
    selection_folds: Iterable[int] = (1, 2, 3, 4),
) -> float:
    """Weight w of ``log_average(a, b, w)`` with the lowest mean per-fold RMSLE over ``selection_folds``.

    ``a`` and ``b`` are prediction tables (R3 schema) with the same keys.
    Folds outside ``selection_folds`` are never read; ties go to the first
    candidate in ascending order.
    """

    selection = [int(f) for f in selection_folds]
    weights = sorted(float(w) for w in candidates)
    if not weights:
        raise ValueError("candidates is empty")
    in_a = a.loc[a["fold_id"].astype(int).isin(selection)]
    in_b = b.loc[b["fold_id"].astype(int).isin(selection)]
    present = set(in_a["fold_id"].astype(int))
    missing = [f for f in selection if f not in present]
    if missing:
        raise ValueError(f"no predictions for selection folds {missing}")

    best_w, best_score = None, np.inf
    for weight in weights:
        blended = log_average(in_a, in_b, weight=weight)
        scores = [_fold_rmsle(group) for _, group in blended.groupby("fold_id", sort=True)]
        score = float(np.mean(scores))
        if score < best_score:
            best_w, best_score = weight, score
    return best_w
