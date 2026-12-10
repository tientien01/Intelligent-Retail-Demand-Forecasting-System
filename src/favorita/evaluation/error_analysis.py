"""Error-analysis helpers for validation predictions (SPEC R5).

Every function takes a prediction table with the R3 schema (``fold_id, date,
store_nbr, family, y_true, y_pred, y_pred_clipped, horizon_day``) and scores
``y_pred_clipped``. Grouping columns are computed only from data available at
each fold's cutoff, so an error breakdown never uses the future it explains.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.external import add_holiday_features, add_store_features

KEY_COLS = ["fold_id", "date", "store_nbr", "family"]
SERIES_COLS = ["store_nbr", "family"]

# Mean daily sales before the cutoff, in sales units (fixed, no fitting).
VOLUME_EDGES = [0.0, 1.0, 10.0, 100.0, 1000.0]
VOLUME_LABELS = ["<1", "1-10", "10-100", "100-1000", ">=1000"]
VOLUME_ORDER = ["zero", *VOLUME_LABELS, "no history"]
DAY_TYPE_ORDER = ["holiday", "payday", "event", "normal"]


def _as_list(by) -> list[str]:
    cols = [by] if isinstance(by, str) else list(by)
    if not cols:
        raise ValueError("`by` needs at least one column")
    return cols


def _sq_log_error(pred: pd.DataFrame) -> pd.Series:
    clipped = pred["y_pred_clipped"].clip(lower=0)
    return (np.log1p(clipped) - np.log1p(pred["y_true"])) ** 2


def rmsle_by(pred: pd.DataFrame, by) -> pd.DataFrame:
    """RMSLE, volume and bias per group, worst group first.

    ``bias`` is ``pred_sum / actual_sum - 1`` (NaN when the group sold
    nothing); ``sq_err_share`` is the group's share of the total squared log
    error, so it shows where the overall RMSLE comes from.
    """

    cols = _as_list(by)
    missing = [c for c in cols if c not in pred.columns]
    if missing:
        raise KeyError(f"Missing group columns: {missing}")

    frame = pred[cols].copy()
    frame["sq"] = _sq_log_error(pred)
    frame["actual"] = pred["y_true"]
    frame["predicted"] = pred["y_pred_clipped"].clip(lower=0)
    table = frame.groupby(cols, observed=True, sort=False).agg(
        sq_sum=("sq", "sum"),
        n_rows=("sq", "size"),
        actual_sum=("actual", "sum"),
        pred_sum=("predicted", "sum"),
    )
    table["rmsle"] = np.sqrt(table["sq_sum"] / table["n_rows"])
    actual = table["actual_sum"].where(table["actual_sum"] > 0)
    table["bias"] = table["pred_sum"] / actual - 1.0
    table["sq_err_share"] = table["sq_sum"] / table["sq_sum"].sum()
    table = table.drop(columns="sq_sum").reset_index()
    ordered = cols + ["rmsle", "n_rows", "actual_sum", "pred_sum", "bias", "sq_err_share"]
    return table[ordered].sort_values("rmsle", ascending=False, ignore_index=True)


def add_day_flags(pred: pd.DataFrame, holidays: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Add ``is_holiday``, ``is_event``, ``is_payday`` and ``day_type``.

    Uses the model's own rules (``features.external.add_holiday_features``:
    transferred days dropped, regional and local holidays only for stores in
    that state or city; payday on the 15th and the month's last day).
    ``day_type`` keeps one label per row: holiday > payday > event > normal.
    """

    keys = pred[["date", "store_nbr"]].drop_duplicates().reset_index(drop=True)
    keys["date"] = pd.to_datetime(keys["date"])
    flags = add_holiday_features(add_store_features(keys, stores), holidays)
    date = flags["date"]
    flags["is_payday"] = ((date.dt.day == 15) | date.dt.is_month_end).astype("int8")
    flags["day_type"] = np.select(
        [flags["is_holiday"] == 1, flags["is_payday"] == 1, flags["is_event"] == 1],
        ["holiday", "payday", "event"],
        default="normal",
    )
    flags = flags[["date", "store_nbr", "is_holiday", "is_event", "is_payday", "day_type"]]

    out = pred.copy()
    merged = pd.to_datetime(out["date"]).to_frame().assign(store_nbr=out["store_nbr"].to_numpy())
    merged = merged.merge(flags, on=["date", "store_nbr"], how="left", validate="many_to_one")
    for col in ["is_holiday", "is_event", "is_payday", "day_type"]:
        out[col] = merged[col].to_numpy()
    return out


def add_volume_bucket(
    pred: pd.DataFrame,
    sales: pd.DataFrame,
    folds: pd.DataFrame,
    window: int = 28,
) -> pd.DataFrame:
    """Bucket each series by its mean daily sales in the ``window`` days up to the fold's cutoff.

    Only ``sales`` rows in ``(train_end - window, train_end]`` are read, so
    the bucket is known at forecast time. Missing days count as zero sales
    (the store was closed or nothing sold). A series with no row in that
    window is ``"no history"``.
    """

    levels = []
    for fold in folds.itertuples(index=False):
        start = fold.train_end - pd.Timedelta(days=window)
        recent = sales.loc[(sales["date"] > start) & (sales["date"] <= fold.train_end)]
        level = recent.groupby(SERIES_COLS, observed=True)["sales"].sum().div(window)
        levels.append(level.rename("pre_cutoff_mean").reset_index().assign(fold_id=fold.fold_id))
    level = pd.concat(levels, ignore_index=True)

    lookup = pred[["fold_id", *SERIES_COLS]].merge(
        level, on=["fold_id", *SERIES_COLS], how="left", validate="many_to_one"
    )
    mean = lookup["pre_cutoff_mean"]
    bucket = pd.cut(mean, bins=[*VOLUME_EDGES, np.inf], labels=VOLUME_LABELS, right=False)
    bucket = bucket.astype(object)
    bucket[mean == 0] = "zero"
    bucket[mean.isna()] = "no history"

    out = pred.copy()
    out["pre_cutoff_mean"] = mean.to_numpy()
    out["volume_bucket"] = pd.Categorical(bucket.to_numpy(), categories=VOLUME_ORDER, ordered=True)
    return out


def compare_models(
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    by,
    names: tuple[str, str] = ("model", "baseline"),
) -> pd.DataFrame:
    """RMSLE of two models per group on identical keys; ``delta`` = a - b (negative: a is better)."""

    cols = _as_list(by)
    key_a = pd.MultiIndex.from_frame(pred_a[KEY_COLS])
    key_b = pd.MultiIndex.from_frame(pred_b[KEY_COLS])
    if key_a.has_duplicates or key_b.has_duplicates or not key_a.sort_values().equals(key_b.sort_values()):
        raise ValueError("Both prediction tables need the same unique (fold_id, date, store_nbr, family) keys")

    a = rmsle_by(pred_a, cols)[cols + ["rmsle", "n_rows"]]
    b = rmsle_by(pred_b, cols)[cols + ["rmsle"]]
    table = a.merge(b, on=cols, suffixes=(f"_{names[0]}", f"_{names[1]}"))
    table["delta"] = table[f"rmsle_{names[0]}"] - table[f"rmsle_{names[1]}"]
    return table.sort_values("delta", ignore_index=True)
