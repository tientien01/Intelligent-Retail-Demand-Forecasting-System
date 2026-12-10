# Execution Plan: R7 code hygiene

Date: 2026-12-10

## Status

Completed

## Outcome

Every open R7 item in `SPEC.md` is done, behavior is unchanged, and
`uv run pytest -q` passes (baseline before the work: 87 passed).

## Context

- Authority: `CLAUDE.md`; acceptance criteria: `SPEC.md` R7.
- Already done before this plan: `[build-system]`/`[project]`, uv,
  `favorita...` imports, English text, dependency trim of torch/dotenv/PyYAML.
- R1–R4 merged to `main` (PR #2).

## Scope

In scope (open R7 items):

- `config.PROJECT_ROOT` from the package location.
- Remove dead modules: `features/builder.py`, `features/feature_engineering.py`,
  `models/trainers.py`, `validation/contracts.build_fold_indices`.
- LightGBM reproducibility: fixed `n_jobs` and seed; `subsample` only with
  `subsample_freq` (enforced in the adapter).
- `models/basline.py` → `baseline.py`; one baseline API (the classes).
- Commented-out code in `pipeline.py` removed.
- Layout: notebooks 02 renamed to `02a_features_ridge.ipynb` and
  `02b_features_lightgbm.ipynb`; README names `00_understanding_data` as the
  data dictionary; `features/preprocess.py` into `models/linear.py`;
  `validation/contracts.py` → `validation/folds.py`; generated feature files in
  `data/processed/`; `artifacts/models/` gitignored and the leaked Ridge
  joblib untracked; empty `app/` removed; `.tientien/state/` gitignored and
  untracked.
- Drop `xgboost` and `catboost` (no rows in R3); regenerate `requirements.txt`.
- A test that `PROJECT_ROOT` does not depend on the working directory.

Out of scope:

- Re-running notebooks (their outputs and `sys.path` blocks refresh on re-run).
- R9 serving, R5 error analysis, R6 README rewrite.

## Approach

One commit per step; `uv run pytest -q` green before each commit.

## Risks And Recovery

- Notebooks reference renamed modules: imports in notebook sources are
  updated by text replacement; notebooks are not re-run here. Roll back with
  `git revert` of the step commit.
- Moving `data/train_features_F*.parquet` (gitignored, local only) into
  `data/processed/`: reversible with `mv`.

## Progress

- [x] 1. `PROJECT_ROOT` from package location + test.
- [x] 2. Remove dead modules; move Ridge preprocessing into `models/linear.py`.
- [x] 3. `validation/contracts.py` → `validation/folds.py`.
- [x] 4. `basline.py` → `baseline.py`, one baseline API.
- [x] 5. LightGBM `subsample`/`subsample_freq` guard + test; notebook 02b params.
- [x] 6. Remove commented-out code in `pipeline.py`.
- [x] 7. Drop XGBoost and CatBoost adapters and dependencies; regenerate `requirements.txt`.
- [x] 8. Repository layout: notebook renames, `data/processed/`, gitignore
      `artifacts/models/` and `.tientien/state/`, remove `app/`, README layout.
- [x] 9. Independent review; SPEC R7 marked done.

## Decisions

- 2026-12-10 (auto): drop XGBoost and CatBoost — SPEC R7 drops them when
  their rows are not in R3, and the R3 table has only baselines, Ridge and
  LightGBM.
- 2026-12-10 (auto): the baseline classes are the one public API; the
  `predict_*` functions become private helpers — the model factory and the
  pipeline use the classes.
- 2026-12-10 (auto): `FROZEN_FEATURE_PATH` and `FEATURE_VERSION` removed
  instead of repointed — nothing reads or writes them; the old
  `train_features_F*.parquet` files were moved to `data/processed/` locally.
- 2026-12-10 (auto): the leaked Ridge joblib is untracked, not deleted from
  disk — the SPEC asks only to remove it from git.

## Needs your input

(none)

## Validation

- Focused proof: new tests for `PROJECT_ROOT` and the subsample guard.
- End-to-end proof: notebooks are not re-run in this plan.
- Done command: `uv run pytest -q`.

## Result

All open R7 items in `SPEC.md` are done in 9 commits on
`refactor/r7-code-hygiene`. `uv run pytest -q`: 99 passed (87 before; new
tests for `PROJECT_ROOT` and the LightGBM subsample guard).

Review (read-only reviewer, fresh context): one medium defect, the subsample
guard read `subsample` before `bagging_fraction`, so `subsample=1.0,
bagging_fraction=0.7` passed without a frequency; fixed with regression cases.

Limits and follow-up:

- `PROJECT_ROOT = Path(__file__).parents[2]` holds only for the editable
  install. R9's Docker image must install editable or add a path override.
- `data/processed/` exists as `config.PROCESSED_DATA_DIR`, but no code writes
  feature files yet; the old leaked-era `train_features_F*.parquet` were moved
  there locally.
- Notebooks were not re-run: outputs, `sys.path` blocks and the 02b params
  change take effect on the next run.
