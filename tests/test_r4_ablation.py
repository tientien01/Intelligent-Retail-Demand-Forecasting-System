"""R4 acceptance tests: ablation table from v1.

Source: docs/plans/active/r4-measured-improvement.md, "Contracts (Lead,
2026-12-10)" item 6. The "kept" rule is the Phase 2-3 one (contract
2026-12-11 item 1): lower selection-fold (1..4) mean by more than 0.002; the
holdout fold (5) is reported but never vetoes.
"""

import numpy as np
import pandas as pd
import pytest

COLUMNS = [
    "step", "model_name", "rmsle_mean", "rmsle_std", "rmsle_min", "rmsle_max",
    "rmsle_holdout", "delta_vs_v1", "delta_vs_best_baseline", "delta_vs_previous_kept", "kept",
]

FOLD_RMSLE = {
    # name: (family, folds 1..5)
    "naive": ("baseline", [0.60] * 5),  # mean 0.60
    "seasonal_average": ("baseline", [0.50] * 5),  # mean 0.50 (best baseline)
    "lightgbm_G5": ("lightgbm", [0.40] * 5),  # v1, mean 0.40
    "lgbm_zero": ("lightgbm", [0.39] * 5),  # 0.39 < 0.398, holdout 0.39 <= 0.40 -> kept
    "lgbm_g6": ("lightgbm", [0.389] * 5),  # 0.389 not < 0.388 (tie band) -> not kept
    "lgbm_tuned": ("lightgbm", [0.37, 0.37, 0.37, 0.37, 0.395]),  # selection 0.37 < 0.388 -> kept (holdout no veto)
    "ensemble": ("ensemble", [0.38] * 5),  # 0.38 not < 0.37 - 0.002 -> not kept
}
STEPS = [
    ("1. v1", "lightgbm_G5"),
    ("2. zero rule", "lgbm_zero"),
    ("3. G6", "lgbm_g6"),
    ("4. tuned", "lgbm_tuned"),
    ("5. ensemble", "ensemble"),
]


SELECTION = dict(selection_folds=(1, 2, 3, 4), holdout_fold=5)


def _fold_metrics() -> pd.DataFrame:
    rows = [
        {"model_name": name, "model_family": family, "fold_id": fold_id, "rmsle": value}
        for name, (family, values) in FOLD_RMSLE.items()
        for fold_id, value in enumerate(values, start=1)
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)


# Contract 6: columns, one row per step in step order (Phase 2-3 adds rmsle_selection_mean)
def test_ablation_table_columns_and_order():
    from favorita.experiments.r4_ablation import ablation_table

    table = ablation_table(_fold_metrics(), STEPS, **SELECTION)
    assert [c for c in table.columns if c in COLUMNS] == COLUMNS
    assert "rmsle_selection_mean" in table.columns
    assert list(table["step"]) == [label for label, _ in STEPS]
    assert list(table["model_name"]) == [name for _, name in STEPS]


# Contract 6: per-step statistics, holdout = fold 5, deltas = this - reference
def test_ablation_table_statistics_and_deltas():
    from favorita.experiments.r4_ablation import ablation_table

    table = ablation_table(_fold_metrics(), STEPS, **SELECTION).set_index("model_name")
    for _, name in STEPS:
        values = FOLD_RMSLE[name][1]
        row = table.loc[name]
        mean = float(np.mean(values))
        assert row["rmsle_mean"] == pytest.approx(mean)
        assert row["rmsle_std"] == pytest.approx(float(np.std(values, ddof=1)), abs=1e-12)
        assert row["rmsle_min"] == pytest.approx(min(values))
        assert row["rmsle_max"] == pytest.approx(max(values))
        assert row["rmsle_holdout"] == pytest.approx(values[4])
        assert row["delta_vs_v1"] == pytest.approx(mean - 0.40)
        assert row["delta_vs_best_baseline"] == pytest.approx(mean - 0.50)

    assert table.loc["lgbm_tuned", "rmsle_mean"] == pytest.approx(0.375)
    assert table.loc["lgbm_zero", "delta_vs_v1"] == pytest.approx(-0.01)  # negative = better
    # previous kept: zero rule for G6 and tuned, tuned for ensemble; deltas of selection means
    assert table.loc["lgbm_zero", "delta_vs_previous_kept"] == pytest.approx(-0.01)
    assert table.loc["lgbm_g6", "delta_vs_previous_kept"] == pytest.approx(-0.001)
    assert table.loc["lgbm_tuned", "delta_vs_previous_kept"] == pytest.approx(0.37 - 0.39)
    assert table.loc["ensemble", "delta_vs_previous_kept"] == pytest.approx(0.38 - 0.37)


# Contract 6 + Phase 2-3: first step kept; kept iff selection mean < previous kept selection mean - tie
def test_ablation_table_kept_rule():
    from favorita.experiments.r4_ablation import ablation_table

    table = ablation_table(_fold_metrics(), STEPS, **SELECTION)
    assert [bool(k) for k in table["kept"]] == [True, True, False, True, False]


# Contract 6: tie band is a parameter; with tie=0 the G6 step (-0.001) is kept and
# becomes the reference for later steps
def test_ablation_table_tie_parameter():
    from favorita.experiments.r4_ablation import ablation_table

    table = ablation_table(_fold_metrics(), STEPS, tie=0.0, **SELECTION)
    assert [bool(k) for k in table["kept"]] == [True, True, True, True, False]
    by_name = table.set_index("model_name")
    assert by_name.loc["lgbm_tuned", "delta_vs_previous_kept"] == pytest.approx(0.37 - 0.389)
    assert by_name.loc["ensemble", "delta_vs_previous_kept"] == pytest.approx(0.38 - 0.37)


# Contract 6: holdout_fold selects the fold shown in rmsle_holdout
def test_ablation_table_holdout_fold_parameter():
    from favorita.experiments.r4_ablation import ablation_table

    table = ablation_table(
        _fold_metrics(), STEPS, selection_folds=(2, 3, 4, 5), holdout_fold=1
    ).set_index("model_name")
    assert table.loc["lgbm_tuned", "rmsle_holdout"] == pytest.approx(0.37)
    # selection mean on folds 2-5 = 0.37625 < 0.388 -> kept
    assert bool(table.loc["lgbm_tuned", "kept"])


# SPEC R4: improvement is measured from v1. Reference rows (design A) are shown
# above the chain but never act as the previous kept step.
def test_ablation_table_reference_rows_do_not_start_the_chain():
    from favorita.experiments.r4_ablation import ablation_table

    metrics = pd.concat(
        [
            _fold_metrics(),
            pd.DataFrame(
                [
                    {"model_name": "design_a", "model_family": "lightgbm", "fold_id": f, "rmsle": 0.30}
                    for f in range(1, 6)
                ]
            ),
        ],
        ignore_index=True,
    )
    table = ablation_table(metrics, STEPS, reference=[("ref: design A", "design_a")], **SELECTION)
    assert list(table["model_name"]) == ["design_a"] + [name for _, name in STEPS]
    assert not bool(table["kept"].iloc[0])
    assert np.isnan(table["delta_vs_previous_kept"].iloc[0])
    assert table["delta_vs_v1"].iloc[0] == pytest.approx(0.30 - 0.40)
    # The chain is the same as without the reference row, although design A is better than v1.
    assert [bool(k) for k in table["kept"].iloc[1:]] == [True, True, False, True, False]
    assert np.isnan(table["delta_vs_previous_kept"].iloc[1])
