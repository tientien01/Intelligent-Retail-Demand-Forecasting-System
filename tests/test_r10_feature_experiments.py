"""Phase 2 acceptance tests: the R10 feature-experiment runner.

Source: Phase 2-3 contract (Lead, 2026-12-11), "Runner (Phase 2)". A tiny
quick run on the synthetic panel: R3 quick artifacts first, then R10 on top.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_synthetic_data

from favorita.config import HORIZON

OUTPUT_FILES = [
    "ablation.csv",
    "fold_metrics.csv",
    "fold_deltas.csv",
    "predictions.parquet",
    "rmsle_by_horizon.csv",
    "final_config.json",
]
CHAIN = [
    "lightgbm_G5",
    "filter_leading_zeros",
    "filter_closures",
    "filter_dead_series",
    "pay_cycle",
    "rel_promo",
    "clean_outliers",
    "quake",
]
OPTION_OF_STEP = {
    "filter_leading_zeros": ("train_filters", "leading_zeros"),
    "filter_closures": ("train_filters", "closures"),
    "filter_dead_series": ("train_filters", "dead_series"),
    "pay_cycle": ("pay_cycle", True),
    "rel_promo": ("rel_promo", True),
    "clean_outliers": ("clean_outliers", True),
    "quake": ("quake", True),
}
TIE = 0.002


def _raw(seed: int = 42) -> dict:
    synthetic = make_synthetic_data(seed)
    return {
        "train": synthetic.sales,
        "stores": synthetic.stores,
        "holidays": synthetic.holidays,
        "oil": synthetic.oil,
        "transactions": synthetic.transactions,
    }


@pytest.fixture(scope="module")
def r10_run(tmp_path_factory):
    from favorita.experiments import r3_results
    from favorita.experiments.r10_feature_experiments import run

    root = tmp_path_factory.mktemp("r10")
    raw = _raw()
    r3_results.run(out=root / "r3", quick=True, data=raw)
    result = run(r3_dir=root / "r3", out=root / "r10", quick=True, data=raw)
    return root / "r10", result


def _chain_rows(ablation: pd.DataFrame) -> pd.DataFrame:
    labels = (ablation["step"].astype(str) + " " + ablation["model_name"].astype(str)).tolist()
    positions = []
    for token in CHAIN:
        hits = [i for i, label in enumerate(labels) if token in label and i not in positions]
        assert hits, f"no ablation row for step {token!r}: {labels}"
        positions.append(hits[0])
    assert positions == sorted(positions), f"chain steps out of order: {labels}"
    return ablation.iloc[positions].assign(token=CHAIN).reset_index(drop=True)


# Runner: every listed output file is written
def test_r10_writes_all_outputs(r10_run):
    out, _ = r10_run
    for name in OUTPUT_FILES:
        assert (out / name).exists(), f"missing {name}"


# Runner: steps in contract order; v1 = R3 lightgbm_G5 reused and kept as the anchor
def test_r10_ablation_chain_order_and_anchor(r10_run):
    out, _ = r10_run
    ablation = pd.read_csv(out / "ablation.csv")
    chain = _chain_rows(ablation)
    assert chain.loc[0, "model_name"] == "lightgbm_G5"
    assert bool(chain.loc[0, "kept"])
    for column in ("rmsle_mean", "rmsle_selection_mean", "rmsle_holdout", "delta_vs_previous_kept", "kept"):
        assert column in ablation.columns


# Runner: keep rule = ablation_table on the selection folds (holdout never decides)
def test_r10_kept_follows_selection_rule(r10_run):
    out, _ = r10_run
    chain = _chain_rows(pd.read_csv(out / "ablation.csv"))
    previous = chain.loc[0, "rmsle_selection_mean"]
    for row in chain.iloc[1:].itertuples():
        expected = bool(row.rmsle_selection_mean < previous - TIE)
        assert bool(row.kept) == expected, row.token
        if expected:
            previous = row.rmsle_selection_mean


# Runner: Ridge comparison ridge_G5 vs ridge_G5_onehot is scored on every fold
def test_r10_ridge_comparison(r10_run):
    out, _ = r10_run
    metrics = pd.read_csv(out / "fold_metrics.csv")
    for column in ("model_name", "fold_id", "rmsle"):
        assert column in metrics.columns
    n_folds = metrics.loc[metrics["model_name"] == "lightgbm_G5", "fold_id"].nunique()
    assert n_folds >= 2
    for name in ("ridge_G5", "ridge_G5_onehot"):
        rows = metrics.loc[metrics["model_name"] == name]
        assert rows["fold_id"].nunique() == n_folds, name
        assert np.isfinite(rows["rmsle"].to_numpy(dtype=float)).all()


# Runner: fold_deltas.csv has the paired_fold_deltas columns
def test_r10_fold_deltas(r10_run):
    out, _ = r10_run
    deltas = pd.read_csv(out / "fold_deltas.csv")
    for column in (
        "step", "model_name", "previous_kept_model", "fold_id",
        "rmsle", "rmsle_previous", "delta", "is_selection_fold",
    ):
        assert column in deltas.columns
    assert len(deltas) > 0
    assert np.allclose(deltas["delta"], deltas["rmsle"] - deltas["rmsle_previous"])
    assert "lightgbm_G5" not in set(deltas["model_name"])


# Runner: predictions and RMSLE by horizon
def test_r10_predictions_and_horizon(r10_run):
    out, _ = r10_run
    predictions = pd.read_parquet(out / "predictions.parquet")
    for column in ("fold_id", "model_name", "date", "store_nbr", "family", "y_true", "y_pred"):
        assert column in predictions.columns
    assert len(predictions) > 0
    by_horizon = pd.read_csv(out / "rmsle_by_horizon.csv")
    assert len(by_horizon) == HORIZON


# Runner: final_config.json parses into FeatureOptions and holds exactly the kept steps
def test_r10_final_config_matches_kept_steps(r10_run):
    from favorita.features.options import FeatureOptions

    out, _ = r10_run
    raw = json.loads((out / "final_config.json").read_text())
    known = {f.name for f in dataclasses.fields(FeatureOptions)}
    assert set(raw) <= known, f"unknown keys {set(raw) - known}"
    options = FeatureOptions(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})

    chain = _chain_rows(pd.read_csv(out / "ablation.csv"))
    for row in chain.iloc[1:].itertuples():
        field, value = OPTION_OF_STEP[row.token]
        current = getattr(options, field)
        enabled = value in current if field == "train_filters" else current is True
        assert enabled == bool(row.kept), f"{row.token}: kept={row.kept} but final config has {field}={current}"


# Runner: main(argv) exposes --r3-dir, --out and --quick
def test_r10_main_cli_flags(capsys):
    from favorita.experiments.r10_feature_experiments import main

    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    usage = capsys.readouterr().out
    for flag in ("--r3-dir", "--out", "--quick"):
        assert flag in usage
