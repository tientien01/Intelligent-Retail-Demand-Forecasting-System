"""Design B: cutoff-anchored direct features (SPEC R1 B).

For a cutoff ``c`` every series gets ``horizon`` rows, one per target date
``c + h`` (h = 1..horizon). History features are "as of c": they read only
sales, transactions and oil dated on or before ``c``. Calendar, holidays,
store metadata and ``onpromotion`` are those of the target date, which are
known in advance. Training rows come from several earlier cutoffs whose
whole horizon ends on or before the fold's ``train_end``.

The (day x series) matrices are built once; each cutoff only reads one row
of each as-of matrix, so many cutoffs cost little more than one.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from ..config import HORIZON
from .grid import build_daily_matrix, daily_series, day_offsets, history_matrices
from .long_lag import SORT_COLS, add_known_in_advance

SERIES_KEYS = ["store_nbr", "family"]
HISTORY_WINDOWS = (7, 14, 28, 56)
# G6 (R4): same weekday last year, and a 7-day window centred on it.
LAST_YEAR_DAYS = 364
LAST_YEAR_WINDOW = tuple(range(LAST_YEAR_DAYS - 3, LAST_YEAR_DAYS + 4))  # 361 .. 367
# R10: relative promotion windows, and the April 2016 earthquake (Manabi).
REL_PROMO_WINDOWS = (28, 56)
QUAKE_START, QUAKE_END = pd.Timestamp("2016-04-16"), pd.Timestamp("2016-04-30")
QUAKE_HISTORY_DAYS = 56


def training_cutoffs(
    train_end,
    n_cutoffs: int = 52,
    step_days: int = 7,
    horizon: int = HORIZON,
) -> list[pd.Timestamp]:
    """Ascending cutoffs ``step_days`` apart; the last is ``train_end - 7 * ceil(horizon / 7)`` days.

    The offset is the smallest whole number of weeks that covers the horizon, so
    every training window ends on or before ``train_end`` and, with weekly steps,
    every training cutoff falls on the same weekday as the forecast cutoff
    ``train_end``: a feature read "at the cutoff" (e.g. last day's sales) then
    has the same weekday in training and at forecast time.
    """

    offset = 7 * int(np.ceil(horizon / 7))
    last = pd.Timestamp(train_end) - pd.Timedelta(days=offset)
    return [last - pd.Timedelta(days=step_days * (n_cutoffs - 1 - i)) for i in range(n_cutoffs)]


class _DirectContext:
    """Matrices shared by every cutoff."""

    def __init__(
        self,
        history_df: pd.DataFrame,
        actual_df: pd.DataFrame,
        end: pd.Timestamp,
        oil_df: pd.DataFrame | None,
        transactions_df: pd.DataFrame | None,
        windows: Iterable[int],
        rel_promo: bool = False,
    ):
        history = history_df.copy()
        history["date"] = pd.to_datetime(history["date"])
        end = max(end, history["date"].max())
        self.sales = build_daily_matrix(history, SERIES_KEYS, "sales", end=end)
        self.start = self.sales.start
        self.n_days = self.sales.n_days
        self.windows = tuple(int(w) for w in windows)
        self.stats = {k: v.astype("float32") for k, v in history_matrices(self.sales.values, self.windows).items()}

        # First day each series has a row (masked or not): "series exists at the cutoff".
        first_date = history.groupby(SERIES_KEYS, observed=True, sort=True)["date"].min()
        self.first_day = day_offsets(first_date.to_numpy(), self.start)

        actual = actual_df.copy()
        actual["date"] = pd.to_datetime(actual["date"])
        rows = day_offsets(actual["date"], self.start)
        cols = self.sales.series_index(actual)
        keep = (rows >= 0) & (rows < self.n_days) & (cols >= 0)
        n_series = len(self.sales.series)
        self.actual = np.full((self.n_days, n_series), np.nan, dtype="float64")
        self.actual[rows[keep], cols[keep]] = actual["sales"].to_numpy(dtype="float64")[keep]
        self.promo = np.zeros((self.n_days, n_series), dtype="float32")
        if "onpromotion" in actual.columns:
            promo = actual["onpromotion"].fillna(0).to_numpy(dtype="float64")
            self.promo[rows[keep], cols[keep]] = promo[keep]

        # R10 rel_promo: mean onpromotion over the W days ending at each day
        # (days without a row are skipped); read at the cutoff row only.
        self.promo_mean: dict[int, np.ndarray] = {}
        if rel_promo:
            observed = np.full((self.n_days, n_series), np.nan, dtype="float64")
            if "onpromotion" in actual.columns:
                observed[rows[keep], cols[keep]] = promo[keep]
            frame = pd.DataFrame(observed)
            for window in REL_PROMO_WINDOWS:
                self.promo_mean[window] = frame.rolling(window, min_periods=1).mean().to_numpy()

        self.trans: dict[int, np.ndarray] = {}
        if transactions_df is not None and "transactions" in transactions_df.columns:
            trans = transactions_df.groupby(["date", "store_nbr"], as_index=False)["transactions"].sum()
            trans["date"] = pd.to_datetime(trans["date"])
            tmat = build_daily_matrix(trans, ["store_nbr"], "transactions", start=self.start, end=end)
            store_col = tmat.series_index(self.sales.series)
            frame = pd.DataFrame(tmat.values)
            for window in (7, 28):
                rolled = frame.rolling(window, min_periods=1).mean().to_numpy()
                per_series = np.full((self.n_days, n_series), np.nan, dtype="float32")
                known = store_col >= 0
                per_series[:, known] = rolled[:, store_col[known]]
                self.trans[window] = per_series

        self.oil: dict[str, np.ndarray] = {}
        if oil_df is not None and "dcoilwtico" in oil_df.columns:
            price = pd.Series(daily_series(oil_df, "dcoilwtico", self.start, end))
            self.oil["oil_last"] = price.to_numpy()
            self.oil["oil_mean_28"] = price.rolling(28, min_periods=1).mean().to_numpy()

    def frame_for(
        self,
        cutoff: pd.Timestamp,
        horizon: int,
        encodings: bool = False,
        rel_promo: bool = False,
        quake: bool = False,
    ) -> pd.DataFrame:
        """History part of the as-of frame for one cutoff (no calendar/holidays yet).

        ``encodings=True`` adds the G6 columns (see ``_encodings``).
        ``rel_promo=True`` adds ``rel_promo_W``: onpromotion on the target date
        divided by the series' mean onpromotion over the W days ending at the
        cutoff (NaN when that mean is 0 or undefined); the context must be
        built with ``rel_promo=True``. ``quake=True`` adds
        ``quake_in_history_56``: 1 when the 56 days ending at the cutoff
        overlap the April 2016 earthquake window.
        """

        cutoff = pd.Timestamp(cutoff)
        ci = int((cutoff - self.start).days)
        if ci < 0 or ci + horizon > self.n_days - 1:
            raise ValueError(f"cutoff {cutoff.date()} + {horizon} days is outside the panel grid")
        active = np.flatnonzero(self.first_day <= ci)
        h = np.tile(np.arange(1, horizon + 1), len(active))
        s = np.repeat(active, horizon)
        target_day = ci + h

        series = self.sales.series.iloc[s].reset_index(drop=True)
        out = pd.DataFrame(
            {
                "date": self.start + pd.to_timedelta(target_day, unit="D"),
                "store_nbr": series["store_nbr"].to_numpy(),
                "family": series["family"].to_numpy(),
                "cutoff": cutoff,
                "h": h.astype("int16"),
                "sales": self.actual[target_day, s],
                "onpromotion": self.promo[target_day, s],
            }
        )
        for name, matrix in self.stats.items():
            if name == "dow_mean_4w":
                # Latest same-weekday day on or before the cutoff, and the 3 weeks before it.
                day = ci - (7 - h % 7) % 7
                values = matrix[np.maximum(day, 0), s]
                out["sales_dow_mean_4w"] = np.where(day >= 0, values, np.nan).astype("float32")
            else:
                out[f"sales_{name}"] = matrix[ci, s]
        for window, matrix in self.trans.items():
            out[f"transactions_mean_{window}"] = matrix[ci, s]
        for name, values in self.oil.items():
            out[name] = np.float32(values[ci])
        if encodings:
            for name, values in self._encodings(ci, horizon, active, s, target_day).items():
                out[name] = values
        if rel_promo:
            if not self.promo_mean:
                raise ValueError("rel_promo=True needs a context built with rel_promo=True")
            target_promo = self.promo[target_day, s].astype("float64")
            for window, means in self.promo_mean.items():
                mean = means[ci, s]
                with np.errstate(all="ignore"):
                    ratio = np.where(np.isfinite(mean) & (mean != 0), target_promo / mean, np.nan)
                out[f"rel_promo_{window}"] = ratio.astype("float32")
        if quake:
            history_start = cutoff - pd.Timedelta(days=QUAKE_HISTORY_DAYS - 1)
            flag = int(history_start <= QUAKE_END and cutoff >= QUAKE_START)
            out["quake_in_history_56"] = np.int8(flag)
        return out

    def _encodings(
        self,
        ci: int,
        horizon: int,
        active: np.ndarray,
        s: np.ndarray,
        target_day: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """G6: last-year sales and cross-series means, all as of cutoff day ``ci``.

        - ``sales_ly``: sales on target day - 364 (NaN before the panel start)
        - ``sales_ly_mean_7``: mean over target day - 367 .. - 361 (NaN if none observed)
        - ``family_mean_28`` / ``store_mean_28``: mean of ``sales_mean_28`` at ``ci``
          over the active series of the same family / the same store
        """

        # Last-year days are at most ci + horizon - 361, which is before the cutoff
        # as long as horizon < 361; so no sales after the cutoff can be read.
        if horizon >= min(LAST_YEAR_WINDOW):
            raise ValueError(f"horizon {horizon} would make the last-year window reach past the cutoff")
        values = self.sales.values
        with np.errstate(all="ignore"):
            ly_day = target_day - LAST_YEAR_DAYS
            sales_ly = np.where(ly_day >= 0, values[np.maximum(ly_day, 0), s], np.nan)

            days = target_day[:, None] - np.asarray(LAST_YEAR_WINDOW)[None, :]
            window = np.where(days >= 0, values[np.maximum(days, 0), s[:, None]], np.nan)
            count = np.sum(~np.isnan(window), axis=1)
            total = np.nansum(window, axis=1)
            ly_mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)

        mean_28 = pd.Series(self.stats["mean_28"][ci, active].astype("float64"))
        series = self.sales.series.iloc[active].reset_index(drop=True)
        # groupby-transform mean skips NaN, so a series without 28-day history does not
        # blank its family or store.
        family_mean = mean_28.groupby(series["family"].to_numpy()).transform("mean").to_numpy()
        store_mean = mean_28.groupby(series["store_nbr"].to_numpy()).transform("mean").to_numpy()

        return {
            "sales_ly": sales_ly.astype("float32"),
            "sales_ly_mean_7": ly_mean.astype("float32"),
            "family_mean_28": np.repeat(family_mean, horizon).astype("float32"),
            "store_mean_28": np.repeat(store_mean, horizon).astype("float32"),
        }


def _build_direct(
    history_df: pd.DataFrame,
    actual_df: pd.DataFrame,
    cutoffs: Sequence,
    *,
    horizon: int = HORIZON,
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
    windows: Iterable[int] = HISTORY_WINDOWS,
    encodings: bool = False,
    rel_promo: bool = False,
    quake: bool = False,
) -> pd.DataFrame:
    cutoffs = [pd.Timestamp(c) for c in cutoffs]
    end = max(cutoffs) + pd.Timedelta(days=horizon)
    context = _DirectContext(history_df, actual_df, end, oil_df, transactions_df, windows, rel_promo=rel_promo)
    frames = [
        context.frame_for(c, horizon, encodings=encodings, rel_promo=rel_promo, quake=quake) for c in cutoffs
    ]
    del context
    out = pd.concat(frames, ignore_index=True)
    del frames
    out = add_known_in_advance(out, stores_df, holidays_df)
    return out.sort_values(["cutoff", *SORT_COLS]).reset_index(drop=True)


def build_asof_features(
    df: pd.DataFrame,
    cutoff,
    *,
    horizon: int = HORIZON,
    stores_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    transactions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per series (with any row dated <= ``cutoff``) and h = 1..horizon."""

    return _build_direct(
        df,
        df,
        [cutoff],
        horizon=horizon,
        stores_df=stores_df,
        holidays_df=holidays_df,
        oil_df=oil_df,
        transactions_df=transactions_df,
    )


def build_direct_frame(df: pd.DataFrame, cutoffs: Sequence, **kwargs) -> pd.DataFrame:
    """Concatenation of ``build_asof_features`` over ``cutoffs`` (matrices built once)."""

    return _build_direct(df, df, cutoffs, **kwargs)
