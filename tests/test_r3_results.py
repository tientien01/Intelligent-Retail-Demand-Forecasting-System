"""R3 acceptance tests: honest results table.

Sources: SPEC.md R3 and docs/plans/active/r3-honest-results-table.md
("Approach > Phase 1" and "Interface contract"). Imports of the code under
test happen inside each test so one missing module does not hide the others.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from favorita.validation.folds import build_validation_folds

from favorita.config import HORIZON
N_CUTOFFS = 4
GROUPS = ["G1", "G2", "G3", "G4", "G5"]
STORE_CATEGORY_COLUMNS = ["city", "state", "type", "cluster"]
NOTEBOOK_03 = Path(__file__).resolve().parents[1] / "notebooks" / "03_model_selection.ipynb"


def _design_b_fold(data, stores_df=None):
    """Train/valid frames and feature columns for the toy design-B fold."""

    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(data.sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    train_df, valid_df, feature_columns = build_fold_dataset(
        data.sales,
        fold,
        design="direct",
        n_cutoffs=N_CUTOFFS,
        step_days=7,
        horizon=HORIZON,
        stores_df=data.stores if stores_df is None else stores_df,
        holidays_df=data.holidays,
        oil_df=data.oil,
        transactions_df=data.transactions,
    )
    return train_df, valid_df, feature_columns


# --- 1. Same target transform ---------------------------------------------


# SPEC R3 "Same target transform": log_target defaults to True in all adapters;
# plan Interface contract > Models (every non-baseline family in the registry)
def test_every_non_baseline_family_defaults_to_log_target():
    from favorita.models.baseline import BaselineModel
    from favorita.models.factory import ModelFactory, ModelRegistry

    families = [
        name
        for name, cls in ModelRegistry._models.items()
        if not issubclass(cls, BaselineModel)
    ]
    assert {"lightgbm", "ridge"} <= set(families), families

    failures = {}
    for family in families:
        model = ModelFactory.create({"model_name": family, "model_family": family, "params": {}})
        value = model.get_params().get("log_target")
        if value is not True:
            failures[family] = value
    assert not failures, f"log_target is not True by default for: {failures}"


# --- 2. Feature groups -----------------------------------------------------


# Plan Interface contract: FEATURE_GROUPS ordered G1..G5, no column in two groups
def test_feature_groups_are_ordered_and_disjoint():
    from favorita.experiments.r3_results import FEATURE_GROUPS

    assert list(FEATURE_GROUPS) == GROUPS
    seen: dict[str, str] = {}
    for group, columns in FEATURE_GROUPS.items():
        assert columns, f"{group} adds no columns"
        assert len(columns) == len(set(columns)), f"duplicate column inside {group}"
        for column in columns:
            assert column not in seen, f"{column} in both {seen[column]} and {group}"
            seen[column] = group


# Plan Interface contract: cumulative_features is cumulative (G1 up to group)
def test_cumulative_features_is_cumulative():
    from favorita.experiments.r3_results import FEATURE_GROUPS, cumulative_features

    previous: list[str] = []
    for group in GROUPS:
        current = cumulative_features(group)
        assert set(previous) < set(current), f"{group} is not a strict superset"
        assert set(current) == set(previous) | set(FEATURE_GROUPS[group])
        previous = current


# Plan Phase 1: union of groups equals design-B feature columns (no column lost)
def test_cumulative_g5_equals_design_b_feature_columns(data):
    from favorita.experiments.r3_results import cumulative_features

    _, _, feature_columns = _design_b_fold(data)
    g5 = set(cumulative_features("G5"))
    assert g5 == set(feature_columns), (
        f"missing from groups: {sorted(set(feature_columns) - g5)}; "
        f"not a feature: {sorted(g5 - set(feature_columns))}"
    )


# Plan Interface contract: unknown group -> KeyError
def test_cumulative_features_unknown_group_raises_key_error():
    from favorita.experiments.r3_results import cumulative_features

    with pytest.raises(KeyError):
        cumulative_features("G6")


# --- 3. Ridge on design B --------------------------------------------------


# Plan Interface contract > Models: Ridge fits on a design-B frame with NaN in
# numeric columns and category columns; predictions finite and >= 0 after clipping
def test_ridge_fits_and_predicts_on_design_b_frame(data):
    from favorita.pipeline import run_fold

    train_df, valid_df, feature_columns = _design_b_fold(data)
    train_df = train_df.copy()

    numeric = [c for c in feature_columns if pd.api.types.is_numeric_dtype(train_df[c])]
    assert numeric
    if not train_df[numeric].isna().any().any():
        train_df.loc[train_df.index[0], numeric[0]] = np.nan
    assert train_df[numeric].isna().any().any(), "toy frame must carry NaN"

    _, predictions, fold_metrics = run_fold(
        fold_id=1,
        train_fold_df=train_df,
        valid_fold_df=valid_df,
        feature_columns=feature_columns,
        target_col="sales",
        model_config={"model_name": "ridge_G5", "model_family": "ridge", "params": {}},
    )

    valid_rows = valid_df["sales"].notna().to_numpy()
    y_pred = predictions["y_pred"].to_numpy(dtype=float)[valid_rows]
    y_clipped = predictions["y_pred_clipped"].to_numpy(dtype=float)[valid_rows]
    assert len(y_pred) > 0
    assert np.isfinite(y_pred).all()
    assert np.isfinite(y_clipped).all() and (y_clipped >= 0).all()
    assert math.isfinite(float(fold_metrics["rmsle"].iloc[0]))


# --- 4. summarise ----------------------------------------------------------

FOLD_RMSLE = {
    # name: (family, [fold1, fold2, fold3])
    "naive": ("baseline", [0.60, 0.70, 0.80]),  # mean 0.70
    "seasonal_average": ("baseline", [0.50, 0.40, 0.60]),  # mean 0.50 (best)
    "lightgbm_G5": ("lightgbm", [0.38, 0.40, 0.42]),  # mean 0.40
    "ridge_G5": ("ridge", [0.45, 0.55, 0.53]),  # mean 0.51
}


def _fold_metrics() -> pd.DataFrame:
    rows = [
        {"model_name": name, "model_family": family, "fold_id": fold_id, "rmsle": value}
        for name, (family, values) in FOLD_RMSLE.items()
        for fold_id, value in enumerate(values, start=1)
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)


# SPEC R3 accept: RMSLE per model, change vs best baseline, per-fold spread;
# plan Interface contract: summarise columns, best baseline, sorting
def test_summarise_reports_spread_and_delta_vs_best_baseline():
    from favorita.experiments.r3_results import summarise

    summary = summarise(_fold_metrics())

    assert list(summary["rmsle_mean"]) == sorted(summary["rmsle_mean"])
    assert list(summary["model_name"]) == ["lightgbm_G5", "seasonal_average", "ridge_G5", "naive"]
    assert len(summary) == 4

    by_name = summary.set_index("model_name")
    best = 0.50
    for name, (_, values) in FOLD_RMSLE.items():
        row = by_name.loc[name]
        expected_mean = float(np.mean(values))
        assert row["rmsle_mean"] == pytest.approx(expected_mean)
        assert row["rmsle_std"] == pytest.approx(float(np.std(values, ddof=1)))
        assert row["rmsle_min"] == pytest.approx(min(values))
        assert row["rmsle_max"] == pytest.approx(max(values))
        assert int(row["n_folds"]) == 3
        assert row["best_baseline"] == "seasonal_average"
        assert row["delta_vs_best_baseline"] == pytest.approx(expected_mean - best)
        assert row["delta_pct_vs_best_baseline"] == pytest.approx((expected_mean - best) / best * 100)

    assert by_name.loc["lightgbm_G5", "delta_vs_best_baseline"] == pytest.approx(-0.10)
    assert by_name.loc["lightgbm_G5", "delta_pct_vs_best_baseline"] == pytest.approx(-20.0)
    assert by_name.loc["naive", "delta_pct_vs_best_baseline"] == pytest.approx(40.0)


# --- 5. rmsle_by_horizon ---------------------------------------------------


# SPEC R3 accept: error by horizon day (1-15); plan Interface contract
def test_rmsle_by_horizon_has_one_row_per_day_and_one_column_per_model():
    from favorita.experiments.r3_results import rmsle_by_horizon

    rng = np.random.default_rng(0)
    rows = []
    for day in range(1, HORIZON + 1):
        y_true = rng.uniform(0, 100, 4)
        rows += [
            {"model_name": "perfect", "horizon_day": day, "y_true": t, "y_pred_clipped": t}
            for t in y_true
        ]
        rows += [
            {"model_name": "double", "horizon_day": day, "y_true": t, "y_pred_clipped": 2 * t + 1}
            for t in y_true
        ]
    predictions = pd.DataFrame(rows)

    table = rmsle_by_horizon(predictions)

    assert list(table.index) == list(range(1, HORIZON + 1))
    assert table.index.name == "horizon_day"
    assert set(table.columns) == {"perfect", "double"}
    assert np.allclose(table["perfect"].to_numpy(dtype=float), 0.0)
    assert (table["double"].to_numpy(dtype=float) > 0).all()

    day1 = predictions[(predictions["model_name"] == "double") & (predictions["horizon_day"] == 1)]
    expected = np.sqrt(np.mean((np.log1p(day1["y_pred_clipped"]) - np.log1p(day1["y_true"])) ** 2))
    assert table.loc[1, "double"] == pytest.approx(expected)


# --- 6. Store category sets ------------------------------------------------


# Plan Interface contract > Features: city/state/type/cluster categories equal the
# sorted unique stores_df values, identical in train and valid, even when a store
# is absent from the sales panel
def test_store_categories_come_from_full_store_table(data):
    extra_store = pd.DataFrame(
        {
            "store_nbr": [99],
            "city": ["Ambato"],
            "state": ["Tungurahua"],
            "type": ["B"],
            "cluster": [1],
        }
    )
    stores_df = pd.concat([data.stores, extra_store], ignore_index=True)
    train_df, valid_df, _ = _design_b_fold(data, stores_df=stores_df)

    for column in STORE_CATEGORY_COLUMNS:
        expected = sorted(stores_df[column].unique().tolist())
        for name, frame in (("train", train_df), ("valid", valid_df)):
            assert column in frame.columns, f"{column} missing from {name}"
            assert isinstance(frame[column].dtype, pd.CategoricalDtype), (
                f"{column} is {frame[column].dtype} in {name}"
            )
            assert list(frame[column].cat.categories) == expected, (
                f"{column} categories in {name}: {list(frame[column].cat.categories)}"
            )
        assert train_df[column].dtype == valid_df[column].dtype


# --- 7. Notebook 03 static check -------------------------------------------


# SPEC R3 "Notebook 03 runs"; plan Interface contract > Notebook
def test_notebook_03_uses_r3_runner_and_no_legacy_paths():
    notebook = json.loads(NOTEBOOK_03.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )

    forbidden = [s for s in ("train_features_F5", "tree_based", "MlflowTracker", "sys.path") if s in code]
    assert not forbidden, f"notebook 03 still contains: {forbidden}"
    assert "favorita.experiments.r3_results" in code
