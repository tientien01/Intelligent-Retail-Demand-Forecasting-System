"""Train the final model and forecast the next 16 days (SPEC R9).

Training and forecasting call the same feature code (``features.presets``,
design B "direct"), and the forecast table is cast to the exact column
dtypes and category sets recorded at training time, so train and serve
encode features identically.

The final model is the R4 result: LightGBM on feature group G5 with the
R3 parameters (no R4 step passed the keep rule). Its validation score is copied from the R4
ablation (README), because ``artifacts/r4/`` is not committed.
"""

import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import HORIZON
from .experiments.r1_designs import load_raw
from .experiments.r3_results import N_ESTIMATORS, cumulative_features, lightgbm_params
from .features.presets import build_fold_dataset, build_fold_features
from .models.tree_based import LightGBMModel

MODEL_NAME = "lightgbm_B_direct_G5"
FEATURE_GROUP = "G5"
N_CUTOFFS = 52
STEP_DAYS = 7

# R4 (2026-12-11): no step beat v1 by more than the 0.002 tie band on folds 1-4
# (Optuna -0.0015, zero rule -0.0002, blend -0.0001, G6 +0.0030), so the final
# model is v1: LightGBM on G5 with the R3 parameters (500 trees).
REFIT_PARAMS = lightgbm_params(N_ESTIMATORS)

# README / artifacts/r4/ablation.csv: RMSLE over the five 16-day validation folds.
VALIDATION = {
    "validation_rmsle": 0.3915,
    "validation_rmsle_std": 0.0109,
    "validation_window": "5 folds x 16 days, 2017-05-28 to 2017-08-15",
    "baseline_name": "log_weekday_profile",
    "baseline_rmsle": 0.4372,
    "validation_note": (
        "Every R4/R10 choice was made on folds 1-4 (RMSLE 0.3874); fold 5 (2017-07-31 to 2017-08-15) "
        "is the holdout for those choices: RMSLE 0.4079 vs 0.5244 for the baseline. Earlier design "
        "choices saw an older 15-day fold covering 08-01..08-15. "
        "Series with no sales before a cutoff are not scored; the forecast gives them 0."
    ),
}

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
KEYS = ["date", "store_nbr", "family"]


def load_test(data_dir: Path) -> pd.DataFrame:
    """test.csv: the forecast window, with promotions known in advance and no sales."""

    return pd.read_csv(
        Path(data_dir) / "test.csv",
        usecols=[*KEYS, "onpromotion"],
        parse_dates=["date"],
        dtype={"store_nbr": "int16", "onpromotion": "float32"},
    )


def _external(data: dict) -> dict:
    return {
        "stores_df": data["stores"],
        "holidays_df": data["holidays"],
        "oil_df": data["oil"],
        "transactions_df": data["transactions"],
    }


def build_training_table(data: dict, cutoff, *, n_cutoffs: int = N_CUTOFFS) -> tuple[pd.DataFrame, list[str]]:
    """Design-B training rows for every weekly cutoff up to ``cutoff``, and the G5 columns."""

    cutoff = pd.Timestamp(cutoff)
    fold = {
        "train_end": cutoff,
        "valid_start": cutoff + pd.Timedelta(days=1),
        "valid_end": cutoff + pd.Timedelta(days=HORIZON),
    }
    table, _, columns = build_fold_dataset(
        data["train"], fold, design="direct", n_cutoffs=n_cutoffs, step_days=STEP_DAYS,
        horizon=HORIZON, **_external(data),
    )
    wanted = set(cumulative_features(FEATURE_GROUP))
    return table, [column for column in columns if column in wanted]


def _schema(table: pd.DataFrame, columns: list[str]) -> dict:
    schema = {}
    for column in columns:
        dtype = table[column].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            schema[column] = {
                "categories": dtype.categories.tolist(),
                "categories_dtype": str(dtype.categories.dtype),
            }
        else:
            schema[column] = {"dtype": str(dtype)}
    return schema


def _apply_schema(frame: pd.DataFrame, schema: dict) -> pd.DataFrame:
    out = frame.copy()
    for column, spec in schema.items():
        if "categories" in spec:
            categories = pd.Index(spec["categories"], dtype=spec["categories_dtype"])
            out[column] = pd.Categorical(out[column].astype(spec["categories_dtype"]), categories=categories)
        else:
            out[column] = out[column].astype(spec["dtype"])
    return out


def train_model(data: dict, cutoff=None, *, params: dict | None = None, n_cutoffs: int = N_CUTOFFS):
    """Fit the final model on all data up to ``cutoff`` (default: the last sales date)."""

    cutoff = pd.Timestamp(cutoff) if cutoff is not None else pd.Timestamp(data["train"]["date"].max())
    table, columns = build_training_table(data, cutoff, n_cutoffs=n_cutoffs)
    params = dict(params or REFIT_PARAMS)
    model = LightGBMModel(**params).fit(table[columns], table["sales"])
    metadata = {
        "model_name": MODEL_NAME,
        "package_version": version("favorita"),
        "cutoff": cutoff.strftime("%Y-%m-%d"),
        "horizon": HORIZON,
        "feature_group": FEATURE_GROUP,
        "n_training_cutoffs": n_cutoffs,
        "n_training_rows": int(len(table)),
        "params": params,
        **VALIDATION,
        "features": columns,
        "schema": _schema(table, columns),
    }
    return model, metadata


def build_forecast_features(data: dict, test: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """As-of features for the ``horizon`` days after the model's cutoff, in the training schema."""

    cutoff = pd.Timestamp(metadata["cutoff"])
    window_end = cutoff + pd.Timedelta(days=metadata["horizon"])
    future = test.loc[(test["date"] > cutoff) & (test["date"] <= window_end), [*KEYS, "onpromotion"]]
    history = data["train"].loc[data["train"]["date"] <= cutoff]
    frame = build_fold_features(
        pd.concat([history, future.assign(sales=np.nan)], ignore_index=True),
        cutoff, design="direct", horizon=metadata["horizon"], **_external(data),
    )
    return _apply_schema(frame.reset_index(drop=True), metadata["schema"])


def forecast(model, metadata: dict, data: dict, test: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """16-day forecast for every store x family in ``test``, clipped at 0.

    A series with no sales history before the cutoff gets 0 (design B has no
    row for it). ``cutoff``, when given, must be the model's training cutoff.
    """

    model_cutoff = pd.Timestamp(metadata["cutoff"])
    if cutoff is not None and pd.Timestamp(cutoff) != model_cutoff:
        raise ValueError(
            f"cutoff {pd.Timestamp(cutoff):%Y-%m-%d} differs from the model's cutoff "
            f"{model_cutoff:%Y-%m-%d}: train again with that cutoff."
        )
    horizon = metadata["horizon"]
    window = pd.date_range(model_cutoff + pd.Timedelta(days=1), periods=horizon, freq="D")
    missing = window.difference(pd.DatetimeIndex(test["date"].unique()))
    if len(missing):
        raise ValueError(
            f"test data must cover the {horizon} days after the cutoff {model_cutoff:%Y-%m-%d}; "
            f"{len(missing)} of the {horizon} days have no rows (first missing: {missing[0]:%Y-%m-%d})."
        )
    features = build_forecast_features(data, test, metadata)
    predicted = features[KEYS].copy()
    predicted["store_nbr"] = predicted["store_nbr"].astype("int64")
    predicted["family"] = predicted["family"].astype(str)
    predicted["sales"] = np.clip(np.asarray(model.predict(features[metadata["features"]]), dtype=float), 0, None)

    window_end = model_cutoff + pd.Timedelta(days=metadata["horizon"])
    grid = test.loc[(test["date"] > model_cutoff) & (test["date"] <= window_end), KEYS].drop_duplicates()
    grid = grid.astype({"store_nbr": "int64", "family": str})
    result = grid.merge(predicted, on=KEYS, how="left")
    result["sales"] = result["sales"].fillna(0.0)
    result["h"] = (result["date"] - model_cutoff).dt.days.astype("int64")
    result = result.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    return result[["date", "store_nbr", "family", "h", "sales"]]


def save_model(model, metadata: dict, model_dir: Path) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE)
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_model(model_dir: Path):
    model_dir = Path(model_dir)
    for name in (MODEL_FILE, METADATA_FILE):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"{model_dir / name} not found: run `favorita train` first.")
    metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
    return joblib.load(model_dir / MODEL_FILE), metadata


__all__ = [
    "build_forecast_features", "build_training_table", "forecast", "load_model", "load_raw",
    "load_test", "save_model", "train_model",
]
