# Execution Plan: R3 honest results table

Date: 2026-12-10

## Status

Completed

## Outcome

One reproducible run produces every number in the README results table:
all 7 baselines, Ridge and LightGBM (design B) on cumulative feature groups
G1–G5, plus one LightGBM design A row, on the same 5 folds (15-day windows,
2017-06-02 → 2017-08-15). The table shows RMSLE, change vs the best
baseline, std and min–max across folds, and error by horizon day 1–15.
Notebook 03 runs top to bottom on a fresh kernel, rebuilds features from
`src/`, and is the single source cited for each row. The leaked 0.377
appears only in a "what I fixed" note.

## Context

- SPEC.md R3 (fairness fixes, notebook 03 scope, acceptance), R4 (v1 = first
  honest LightGBM score), R6, R7, R9.
- CLAUDE.md: every score names its baseline and validation window.
- R1 result (docs/plans/completed/r1-leakage-free-validation.md):
  `build_fold_dataset(design="direct")` gives 48 leakage-free features;
  LightGBM B 0.3924, A 0.4029, seasonal average 0.4606; follow-ups:
  determinism, category sets, notebook 03 on the old leaky builders.
- Code facts (Architect scout, 2026-12-10):
  - Notebook 03 (37 cells) reads `train_features_F5.parquet` (cell 3),
    needs an MLflow server at 127.0.0.1:5000 (cell 1), uses
    `model_family` `tree_based` / `linear` / `elasticnet`, which
    `ModelFactory.create` rejects (factory.py:58-66); cells 22–29 never ran;
    sections 06–12 are empty headings.
  - `run_model_selection` (pipeline.py:209-238) cannot run design B.
  - LightGBM and Ridge default `log_target=True` (tree_based.py:14,
    linear.py:22); XGBoost and CatBoost train on raw sales
    (tree_based.py:36-72).
  - Ridge pipeline (features/preprocess.py): median impute + indicator,
    scaler, one-hot. On design B it sees level-scale sales stats against a
    log target, and 1.39M training rows could densify to ≈ 2 GB.
  - LightGBM B: ≈ 22 s fit + 5 s features per fold.

## Scope

In scope:

- `favorita.experiments.r3_results` runner and `FEATURE_GROUPS`.
- Ridge: `log1p` of level-scale `sales_*` / `transactions_*` inputs, sparse
  or float32 design matrix.
- LightGBM determinism (`deterministic=True`, `force_row_wise=True`,
  `n_jobs=8`, seed 42); `city/state/type/cluster` categories from the
  full store table.
- Notebook 03 rewrite and fresh-kernel run; superseded header on
  notebooks 02a/02b.
- README results section rewrite.

Out of scope:

- R4 (zero-sales rule, encodings, Optuna, ensemble), R5, R9.
- Renaming notebooks and deleting dead modules (R7).
- Porting the old leaky builders; they stay for notebooks 02 only.

## Approach

Team mode, high risk tier: Test-author first, Builder, Verifier, then
Reviewer + Skeptic.

Phase 0. Branch `feat/r3-honest-results` from `feat/r1-leakage-free-validation`.

Phase 1. Acceptance tests (Test-author):
- Every non-baseline model built by the registry with empty params has
  `log_target` True.
- `FEATURE_GROUPS` is cumulative, no column in two groups, and the union
  equals `build_fold_dataset(design="direct")` feature columns on the toy
  fixture (a new feature cannot silently land in no group).
- Ridge fits and predicts finite, non-negative values on a toy design-B
  frame with NaN and category columns.
- Summary helper: delta vs best baseline (absolute and %), std, min, max;
  horizon table has 15 rows.
- Categories of `city/state/type/cluster` are identical in train and
  valid frames even when a store is absent from one of them.
- Static check on notebook 03 JSON: no `train_features_F5`, `tree_based`,
  `MlflowTracker`, `sys.path`.

Phase 2. Adapters (Builder): Ridge input transform and sparse output;
LightGBM determinism; category sets; XGBoost/CatBoost per Q1.

Phase 3. Runner (Builder): `uv run python -m favorita.experiments.r3_results
[--quick]`, loop over folds, build each fold once, run every
(model, group) on a column subset, write `artifacts/r3/` (`fold_metrics.csv`,
`summary.csv`, `rmsle_by_horizon.csv`, `predictions.parquet`).

Feature groups (design B, cumulative):
- G1 calendar: `store_nbr`, `family`, `h`, calendar columns.
- G2 + sales levels: `sales_last`, `sales_mean_*`, `sales_std_*`.
- G3 + weekday and intermittency: `sales_dow_mean_4w`,
  `sales_zero_rate_*`, `sales_days_since_sale`.
- G4 + external: holiday flags, `days_to_holiday`, oil, transactions,
  `city`, `state`, `type`, `cluster`.
- G5 + promotions: `onpromotion`, `holiday_x_onpromotion` (all 48 = v1).

Phase 4. Notebook 03 (Builder, Verifier runs it): sections 0 Config (no
`sys.path`, no MLflow), 1 Raw data and contract, 2 Feature audit (fold 5
frame by group, NaN rates, pointer to `tests/test_leakage.py`), 3
Validation folds, 4 Baselines, 5 LightGBM G1–G5 and A, 6 Ridge G1–G5,
7 Comparison and final model. It calls the runner and displays
`artifacts/r3/`. Executed with `uv run jupyter nbconvert --to notebook
--execute --inplace` (manual: data is not in CI). Notebooks 02a/02b get a
"superseded: leaked features, see notebook 03" header, not re-run.

Phase 5. README: one results table (baselines, Ridge G1–G5, LightGBM
G1–G5, LightGBM A), horizon table or plot, source line "notebook 03 →
`artifacts/r3/summary.csv`", "what I fixed" note with 0.377, fix the
"Ridge champion" limits line.

Phase 6. Reviewer + Skeptic on the branch; at most two fix rounds;
commits per phase after the suite is green.

## Interface contract

Fixed by the Lead before tests are written.

`favorita.experiments.r3_results`
- `FEATURE_GROUPS: dict[str, list[str]]`, ordered `G1`..`G5`; each value
  lists only the columns that group adds (no column in two groups).
- `cumulative_features(group: str) -> list[str]`: columns of `G1` up to and
  including `group`; `cumulative_features("G5")` equals the
  `feature_columns` from `build_fold_dataset(design="direct")` as a set.
  Unknown group → `KeyError`.
- `summarise(fold_metrics) -> DataFrame`: input columns `model_name`,
  `model_family`, `fold_id`, `rmsle`. One row per model with `model_name`,
  `rmsle_mean`, `rmsle_std`, `rmsle_min`, `rmsle_max`, `n_folds`,
  `best_baseline`, `delta_vs_best_baseline` (mean − best baseline mean),
  `delta_pct_vs_best_baseline` (delta / best baseline mean × 100). The best
  baseline is the lowest mean among rows with `model_family == "baseline"`.
  Sorted by `rmsle_mean`.
- `rmsle_by_horizon(predictions) -> DataFrame`: input columns `model_name`,
  `horizon_day`, `y_true`, `y_pred_clipped`; index `horizon_day` 1..15, one
  column per model.
- CLI: `uv run python -m favorita.experiments.r3_results [--data-dir data/raw]
  [--out artifacts/r3] [--quick]`; writes `fold_metrics.csv`, `summary.csv`,
  `rmsle_by_horizon.csv`, `predictions.parquet`.
- Model names in outputs: `lightgbm_G1`..`lightgbm_G5`, `lightgbm_A_long_lag`,
  `ridge_G1`..`ridge_G5`, plus the 7 baseline registry names.

Models
- `ModelFactory.create({"model_name": n, "model_family": f, "params": {}})`
  for every non-baseline family in the registry gives
  `get_params()["log_target"] is True`.
- Ridge (`model_family="ridge"`) fits and predicts on a design-B frame with
  NaN in numeric columns and pandas category columns; predictions are
  finite and ≥ 0 after the pipeline's clipping.

Features
- `build_fold_dataset(..., stores_df=stores_df)`: `city`, `state`, `type`,
  `cluster` are categoricals whose categories equal the sorted unique
  values of `stores_df`, identical in train and valid frames.

Notebook
- `notebooks/03_model_selection.ipynb` source cells contain none of
  `train_features_F5`, `tree_based`, `MlflowTracker`, `sys.path`, and import
  from `favorita.experiments.r3_results`.

Contract clarifications after phase 1 (Lead, 2026-12-10): `rmsle_std` is
the sample std (ddof=1, pandas default); `rmsle_by_horizon` index is named
`horizon_day` and uses RMSLE on `y_pred_clipped`; `cluster` categories are
the sorted integers from `stores_df`. The Ridge test passes before the
change and guards the `log1p`/sparse refactor against regressions.

## Risks And Recovery

- Ridge too slow or too large on 1.39M rows → sparse output; else
  subsample training cutoffs for Ridge only and say so in the table.
- Notebook run ≈ 15 min → `--quick` while iterating, one full run.
- Determinism moves v1 slightly from 0.3924 → R4 deltas use the R3 v1.
- `run_fold` called outside `run_model_across_folds` → share the
  `horizon_day` logic through a small helper in `pipeline.py`.
- G1–G5 order changes the story → order fixed in this plan, mirrors the
  old README table so the "what I fixed" note compares like with like.

## Progress

- [x] 0. Branch
- [x] 1. Acceptance tests (red): 9 failed for missing behavior, Ridge guard green
- [x] 2. Adapters
- [x] 3. Runner, quick then full run
- [x] 4. Notebook 03 rewrite and fresh-kernel run
- [x] 5. README
- [x] 6. Review, commits

## Decisions

- 2026-12-10 (auto): one runner module, called by notebook 03 — one code
  path, one run, one CSV per number; R4 and R9 reuse it.
- 2026-12-10 (auto): MLflow out of notebook 03 and R3; CSV artifacts are
  the record; `tracking/` stays for R4 Optuna.
- 2026-12-10 (auto): only design B gets feature groups; design A appears
  once, with all its features.

- 2026-12-10 (user): drop XGBoost/CatBoost from the R3 table (removal
  under R7); one design A row; Ridge on the same groups with `log1p` of
  level-scale inputs; notebooks 02 get a superseded header; spread = std
  and min–max.
- 2026-12-10 (auto): XGBoost and CatBoost adapters still get
  `log_target=True` by default (two lines), so SPEC's "every adapter"
  rule holds while they remain in the registry until R7.

- 2026-12-10 (auto, review round 1): Skeptic M1 showed the arithmetic
  seasonal average is a weak baseline for RMSLE (a log-scale version scored
  ≈ 0.435 in its scratch script). Added baseline `log_weekday_profile`
  (14-day log level + 56-day log weekday profile) to the registry, test
  first, and re-ran notebook 03 so the number has one source.
- 2026-12-10 (Lead): `test_every_non_baseline_family_defaults_to_log_target`
  now excludes subclasses of `BaselineModel` instead of five named classes;
  the Builder escalated it correctly when the new baseline tripped it. The
  intent ("every non-baseline model") is unchanged.
- 2026-12-10 (auto): Ridge design matrix is dense float64, not sparse or
  float32: float32 made scikit-learn fall back to a slow solver (705 s,
  11.5 GB) vs 11.7 s and 5.2 GB in float64 (Builder measurement).

## Needs your input

- [x] 2026-12-10 — XGBoost and CatBoost? Options: (a) drop from R3, remove
  them under R7; (b) add `log_target` and run them on G5 only. Recommend
  (a): SPEC's slip order drops them first, and two more model families add
  runtime without changing the story. Blocks: phase 2.
- [x] 2026-12-10 — Design A row in the table? Options: (a) yes, one row,
  re-run in the R3 run (≈ 2 min); (b) no, cite R1. Recommend (a): keeps
  every number in one source. Blocks: phase 3.
- [x] 2026-12-10 — Ridge features? Options: (a) same groups plus `log1p` of
  level-scale inputs, no interactions; (b) port the notebook-02 linear
  features (interactions, low-demand). Recommend (a): Ridge is the linear
  reference, not a contender. Blocks: phase 2.
- [x] 2026-12-10 — Notebooks 02a/02b? Options: (a) "superseded" header,
  no re-run; (b) re-run on the new features. Recommend (a): notebook 03's
  groups replace their ablations. Blocks: phase 4.
- [x] 2026-12-10 — Spread column? Recommend std and min–max across folds.
  Blocks: nothing.

## Validation

- Focused proof: new tests pass; `uv run python -m
  favorita.experiments.r3_results --quick` completes.
- End-to-end proof: notebook 03 executes on a fresh kernel; README numbers
  match `artifacts/r3/summary.csv`; G5 LightGBM within ≈ 0.005 of R1's
  0.3924; error grows with horizon.
- Done command: `uv run pytest -q`

## Result

Source: `notebooks/03_model_selection.ipynb` → `favorita.experiments.r3_results`
→ `artifacts/r3/summary.csv` (gitignored). Fresh-kernel run: 690 s, 0 errors.
5 folds × 15 days (2017-06-02 → 2017-08-15), 26,730 rows per fold, identical
rows for all 19 models (asserted in the runner).

| Model | RMSLE | Std | vs best baseline |
|---|---:|---:|---:|
| LightGBM G5 (v1) | 0.3924 | 0.0089 | −9.8% |
| LightGBM A (long lag) | 0.4029 | 0.0220 | −7.3% |
| LightGBM G2 / G3 / G4 | 0.4113 / 0.4100 / 0.4116 | ≈ 0.03 | ≈ −5.5% |
| Ridge G5 | 0.4323 | 0.0364 | −0.6% |
| log_weekday_profile (best baseline) | 0.4348 | 0.0494 | – |
| seasonal_average | 0.4606 | 0.0413 | +5.9% |
| LightGBM G1 | 0.5423 | 0.1101 | +24.7% |

- v1 for R4 is LightGBM G5 = 0.3924 against log_weekday_profile 0.4348.
- Review round 1: Reviewer (no high; row-parity assert added, notebook
  text fixed); Skeptic (no high; M1 weak baseline → new baseline added and
  run repeated, headline gain 14.8% → 9.8%; M2 promotions gain concentrated
  in fold 5 → stated in README and notebook). Skeptic recomputed every
  score from predictions.parquet with zero difference.
- Tests: 58 passed.
- Follow-ups: `R3_REUSE` does not check that cached CSVs match the code
  (low); XGBoost/CatBoost adapters and `features/builder.py` removal (R7);
  zero-sales rule and encodings (R4).
