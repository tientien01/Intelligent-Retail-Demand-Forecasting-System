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


def add_promo_flag(pred: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Add ``onpromotion`` (items on promotion that day) and ``on_promo`` (> 0).

    Promotions are known in advance for the forecast window (SPEC R1), so this
    grouping uses no future sales. Rows without a match get 0 items.
    """

    keys = ["date", "store_nbr", "family"]
    promo = train[keys + ["onpromotion"]].copy()
    promo["date"] = pd.to_datetime(promo["date"])
    lookup = pred[keys].copy()
    lookup["date"] = pd.to_datetime(lookup["date"])
    lookup["store_nbr"] = lookup["store_nbr"].astype(promo["store_nbr"].dtype)
    lookup["family"] = lookup["family"].astype(str)
    promo["family"] = promo["family"].astype(str)
    merged = lookup.merge(promo, on=keys, how="left", validate="many_to_one")

    out = pred.copy()
    out["onpromotion"] = merged["onpromotion"].fillna(0).to_numpy()
    out["on_promo"] = out["onpromotion"] > 0
    return out


def error_table(
    pred: pd.DataFrame,
    base: pd.DataFrame,
    by,
    names: tuple[str, str] = ("model", "baseline"),
) -> pd.DataFrame:
    """One row per group: rows, row share, RMSLE of both models, delta, model bias and error share.

    Combines :func:`compare_models` and :func:`rmsle_by`; groups keep the
    order of :func:`compare_models` (best delta first).
    """

    cols = _as_list(by)
    table = compare_models(pred, base, cols, names=names)
    detail = rmsle_by(pred, cols)[cols + ["bias", "sq_err_share"]]
    table = table.merge(detail, on=cols, how="left")
    table["row_share"] = table["n_rows"] / len(pred)
    ordered = cols + ["n_rows", "row_share", f"rmsle_{names[0]}", f"rmsle_{names[1]}", "delta", "bias", "sq_err_share"]
    return table[ordered]


def fold_summary(
    pred: pd.DataFrame,
    base: pd.DataFrame,
    holdout_fold: int = 5,
    names: tuple[str, str] = ("model", "baseline"),
) -> pd.DataFrame:
    """Per-fold RMSLE of both models plus the summary rows used to report a score.

    Rows: one per fold, then ``selection folds (mean)`` (every fold except
    ``holdout_fold``), ``holdout fold``, ``all folds (mean)`` and ``pooled``
    (RMSLE over all rows at once).
    """

    a, b = (f"rmsle_{n}" for n in names)
    per_fold = compare_models(pred, base, "fold_id", names=names).sort_values("fold_id")
    per_fold = per_fold.set_index(per_fold["fold_id"].map(lambda f: f"fold {int(f)}"))[[a, b]]
    if holdout_fold not in set(pred["fold_id"]):
        raise ValueError(f"holdout fold {holdout_fold} not in predictions")

    is_holdout = per_fold.index == f"fold {holdout_fold}"
    pooled = [
        float(np.sqrt(_sq_log_error(frame).mean())) for frame in (pred, base)
    ]
    summary = pd.DataFrame(
        [
            per_fold[~is_holdout].mean().to_numpy(),
            per_fold[is_holdout].iloc[0].to_numpy(),
            per_fold.mean().to_numpy(),
            pooled,
        ],
        columns=[a, b],
        index=["selection folds (mean)", "holdout fold", "all folds (mean)", "pooled"],
    )
    table = pd.concat([per_fold, summary])
    table["delta"] = table[a] - table[b]
    table["relative_gain"] = -table["delta"] / table[b]
    return table


def business_metrics(pred: pd.DataFrame, by=None) -> pd.DataFrame:
    """Error in sales units: MAE, WAPE, bias and the units under- and over-forecast.

    ``wape`` = sum |actual - predicted| / sum actual; ``bias`` = predicted
    total / actual total - 1 (negative: under-forecast, a stock-out risk if
    orders follow the forecast). With ``by=None`` one row covers all rows.
    """

    frame = pd.DataFrame({
        "actual": pred["y_true"].to_numpy(),
        "predicted": pred["y_pred_clipped"].clip(lower=0).to_numpy(),
    })
    error = frame["predicted"] - frame["actual"]
    frame["abs_err"] = error.abs()
    frame["under"] = (-error).clip(lower=0)
    frame["over"] = error.clip(lower=0)
    if by is None:
        frame["_all"] = "all"
        cols = ["_all"]
    else:
        cols = _as_list(by)
        for col in cols:
            frame[col] = pred[col].to_numpy()

    table = frame.groupby(cols, observed=True, sort=False).agg(
        n_rows=("actual", "size"),
        actual_sum=("actual", "sum"),
        pred_sum=("predicted", "sum"),
        abs_err_sum=("abs_err", "sum"),
        under_units=("under", "sum"),
        over_units=("over", "sum"),
    )
    actual = table["actual_sum"].where(table["actual_sum"] > 0)
    table["mae"] = table["abs_err_sum"] / table["n_rows"]
    table["wape"] = table["abs_err_sum"] / actual
    table["bias"] = table["pred_sum"] / actual - 1.0
    table = table.drop(columns="abs_err_sum").reset_index()
    if by is None:
        table = table.drop(columns="_all")
        cols = []
    return table[cols + ["n_rows", "actual_sum", "pred_sum", "mae", "wape", "bias", "under_units", "over_units"]]


def between_group_share(pred: pd.DataFrame, by) -> float:
    """Share of the variance of the per-row squared log error that lies between groups (eta squared).

    0 means the groups all have the same mean error; 1 means all the
    variation is between groups. It lets cuts with different numbers of
    groups be compared on one scale (a cut with more groups gains a little by
    construction).
    """

    cols = _as_list(by)
    sq = _sq_log_error(pred)
    total = float(((sq - sq.mean()) ** 2).sum())
    if total == 0:
        return 0.0
    group_mean = sq.groupby([pred[c] for c in cols], observed=True).transform("mean")
    return float(((group_mean - sq.mean()) ** 2).sum() / total)


def worst_series(pred: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The ``n`` (store, family) series with the highest RMSLE over all their rows.

    Adds what helps explain each one: mean actual and predicted sales, bias,
    the share of days with zero actual sales, and the fold where the series
    scored worst with that fold's RMSLE.
    """

    table = rmsle_by(pred, SERIES_COLS)
    frame = pred[SERIES_COLS + ["fold_id"]].copy()
    frame["sq"] = _sq_log_error(pred)
    frame["zero"] = (pred["y_true"] == 0).astype(float)
    by_fold = frame.groupby(SERIES_COLS + ["fold_id"], observed=True)["sq"].mean().pow(0.5)
    by_fold = by_fold.rename("fold_rmsle").reset_index()
    worst_fold = by_fold.loc[by_fold.groupby(SERIES_COLS, observed=True)["fold_rmsle"].idxmax()]
    worst_fold = worst_fold.rename(columns={"fold_id": "worst_fold", "fold_rmsle": "worst_fold_rmsle"})
    zero_share = frame.groupby(SERIES_COLS, observed=True)["zero"].mean().rename("zero_share").reset_index()

    table = table.merge(zero_share, on=SERIES_COLS).merge(worst_fold, on=SERIES_COLS)
    table["actual_mean"] = table["actual_sum"] / table["n_rows"]
    table["pred_mean"] = table["pred_sum"] / table["n_rows"]
    table = table.sort_values("rmsle", ascending=False, ignore_index=True).head(n)
    return table[SERIES_COLS + ["rmsle", "sq_err_share", "actual_mean", "pred_mean", "bias",
                                "zero_share", "worst_fold", "worst_fold_rmsle"]]
