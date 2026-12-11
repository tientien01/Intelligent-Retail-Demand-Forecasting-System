"""Phase 2-3 acceptance tests: selection-fold ablation table and paired fold deltas.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 1. Every keep/drop
decision uses the selection folds (1..4) only; fold 5 is the holdout:
reported, never used to decide. Tie band 0.002 RMSLE.
"""

import numpy as np
import pandas as pd
import pytest

SELECTION = (1, 2, 3, 4)
HOLDOUT = 5
CONTRACT_COLUMNS = [
    "step", "model_name", "rmsle_mean", "rmsle_selection_mean",
    "rmsle_holdout", "delta_vs_previous_kept", "kept",
]

FOLD_RMSLE = {
    # name: folds 1..5
    "v1": [0.40] * 5,  # anchor, selection mean 0.40
    "s2": [0.39] * 4 + [0.50],  # 0.39 < 0.398 -> kept although worse on the holdout
    "s3": [0.389] * 4 + [0.30],  # 0.389 not < 0.388 -> not kept although better on the holdout
    "s4": [0.37] * 4 + [0.40],  # 0.37 < 0.388 -> kept
    "s5": [0.369] * 5,  # 0.369 not < 0.368 -> not kept
}
STEPS = [("1. v1", "v1"), ("2. a", "s2"), ("3. b", "s3"), ("4. c", "s4"), ("5. d", "s5")]
PREVIOUS_KEPT = {"s2": "v1", "s3": "s2", "s4": "s2", "s5": "s4"}


def _fold_metrics(values: dict[str, list[float]] = FOLD_RMSLE) -> pd.DataFrame:
    rows = [
        {"model_name": name, "fold_id": fold_id, "rmsle": value}
        for name, folds in values.items()
        for fold_id, value in enumerate(folds, start=1)
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)


def _table(metrics=None, **kwargs):
    from favorita.experiments.ablation import ablation_table

    kwargs.setdefault("selection_folds", SELECTION)
    kwargs.setdefault("holdout_fold", HOLDOUT)
    return ablation_table(_fold_metrics() if metrics is None else metrics, STEPS, **kwargs)


# Contract 1: one row per step in step order, with the contract columns
def test_ablation_table_rows_and_columns():
    table = _table()
    for column in CONTRACT_COLUMNS:
        assert column in table.columns, f"missing column {column}"
    assert list(table["step"]) == [label for label, _ in STEPS]
    assert list(table["model_name"]) == [name for _, name in STEPS]


# Contract 1: rmsle_mean over all folds, selection mean over folds 1..4, holdout = fold 5
def test_ablation_table_statistics():
    table = _table().set_index("model_name")
    for name, values in FOLD_RMSLE.items():
        assert table.loc[name, "rmsle_mean"] == pytest.approx(float(np.mean(values)))
        assert table.loc[name, "rmsle_selection_mean"] == pytest.approx(float(np.mean(values[:4])))
        assert table.loc[name, "rmsle_holdout"] == pytest.approx(values[4])
    assert table.loc["s2", "rmsle_mean"] == pytest.approx(0.412)


# Contract 1: delta_vs_previous_kept uses selection means
def test_ablation_table_delta_vs_previous_kept_uses_selection_mean():
    table = _table().set_index("model_name")
    assert table.loc["s2", "delta_vs_previous_kept"] == pytest.approx(0.39 - 0.40)
    assert table.loc["s3", "delta_vs_previous_kept"] == pytest.approx(0.389 - 0.39)
    assert table.loc["s4", "delta_vs_previous_kept"] == pytest.approx(0.37 - 0.39)
    assert table.loc["s5", "delta_vs_previous_kept"] == pytest.approx(0.369 - 0.37)


# Contract 1: anchor kept; kept iff selection_mean < previous_kept_selection_mean - tie;
# the holdout never vetoes (s2) nor rescues (s3)
def test_ablation_table_kept_rule():
    table = _table()
    assert [bool(k) for k in table["kept"]] == [True, True, False, True, False]


# Contract 1: two inputs identical on folds 1-4 but different on fold 5 give identical `kept`
@pytest.mark.parametrize("fold5", [0.0, 0.1, 5.0])
def test_ablation_table_holdout_never_changes_kept(fold5):
    changed = {name: values[:4] + [fold5 + 0.01 * i] for i, (name, values) in enumerate(FOLD_RMSLE.items())}
    base, other = _table(), _table(_fold_metrics(changed))
    assert list(other["kept"]) == list(base["kept"])
    assert np.allclose(other["rmsle_selection_mean"], base["rmsle_selection_mean"])
    assert np.allclose(other["delta_vs_previous_kept"], base["delta_vs_previous_kept"], equal_nan=True)


# Contract 1: the tie band is a parameter (default 0.002)
def test_ablation_table_tie_parameter():
    default = _table()
    explicit = _table(tie=0.002)
    assert list(default["kept"]) == list(explicit["kept"])
    zero = _table(tie=0.0)
    assert [bool(k) for k in zero["kept"]] == [True, True, True, True, True]
    big = _table(tie=0.05)
    assert [bool(k) for k in big["kept"]] == [True, False, False, False, False]


# Contract 1: selection_folds decide; other folds are ignored by the rule
def test_ablation_table_selection_folds_parameter():
    values = {
        "v1": [0.40, 0.40, 0.40, 0.40, 0.40],
        "s2": [0.30, 0.30, 0.60, 0.60, 0.40],  # better on folds 1-2, worse on 3-4
        "s3": [0.20, 0.20, 0.20, 0.20, 0.20],
        "s4": [0.20, 0.20, 0.20, 0.20, 0.20],
        "s5": [0.20, 0.20, 0.20, 0.20, 0.20],
    }
    on_12 = _table(_fold_metrics(values), selection_folds=(1, 2)).set_index("model_name")
    on_34 = _table(_fold_metrics(values), selection_folds=(3, 4)).set_index("model_name")
    assert bool(on_12.loc["s2", "kept"]) and on_12.loc["s2", "rmsle_selection_mean"] == pytest.approx(0.30)
    assert not bool(on_34.loc["s2", "kept"]) and on_34.loc["s2", "rmsle_selection_mean"] == pytest.approx(0.60)


# Contract 1: paired_fold_deltas columns; anchor has no rows; one row per (step, fold)
def test_paired_fold_deltas_rows_and_values():
    from favorita.experiments.ablation import paired_fold_deltas

    metrics = _fold_metrics()
    table = _table(metrics)
    deltas = paired_fold_deltas(metrics, table)

    for column in [
        "step", "model_name", "previous_kept_model", "fold_id",
        "rmsle", "rmsle_previous", "delta", "is_selection_fold",
    ]:
        assert column in deltas.columns, f"missing column {column}"
    assert "v1" not in set(deltas["model_name"])
    assert len(deltas) == 4 * 5
    for row in deltas.itertuples():
        fold = int(row.fold_id)
        assert row.previous_kept_model == PREVIOUS_KEPT[row.model_name]
        assert row.rmsle == pytest.approx(FOLD_RMSLE[row.model_name][fold - 1])
        assert row.rmsle_previous == pytest.approx(FOLD_RMSLE[row.previous_kept_model][fold - 1])
        assert row.delta == pytest.approx(row.rmsle - row.rmsle_previous)
        assert bool(row.is_selection_fold) == (fold in SELECTION)
    steps = dict(STEPS)
    for row in deltas.itertuples():
        assert steps[row.step] == row.model_name


# Contract 1: r4_ablation re-exports both names
def test_r4_ablation_reexports():
    from favorita.experiments import ablation, r4_ablation

    assert r4_ablation.ablation_table is ablation.ablation_table
    assert r4_ablation.paired_fold_deltas is ablation.paired_fold_deltas
