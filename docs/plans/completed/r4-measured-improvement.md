# Execution Plan: R4 measured improvement (ablation from v1)

Date: 2026-12-10

## Status

Completed 2026-12-10

## Outcome

An ablation table in the README and notebook 03 that starts at v1 (LightGBM
design B, G5 = 0.3924, best baseline `log_weekday_profile` = 0.4348, 5 folds ×
15 days, 2017-06-02 → 2017-08-15) and lists every R4 step with mean RMSLE,
delta vs v1, delta vs best baseline, per-fold std and min–max, the fold-5
score, and "kept / not kept". All numbers come from one runner and one CSV.

## Context

- SPEC.md R4 (steps 1–5; steps 1–2 required, 3–5 stretch), R3 (notebook 03
  keeps a tuning and an ensemble section only if R4 does them), schedule
  (R4 steps 1–2 on day 2, slip order drops steps 3–5 before Azure).
- CLAUDE.md: no leakage, time-based split, every score names its baseline
  and window.
- R3 plan (completed): `favorita.experiments.r3_results` is the single code
  path; `artifacts/r3/predictions.parquet` holds per-row predictions for all
  19 models (fold_id, model_name, date, store_nbr, family, y_true, y_pred,
  y_pred_clipped, horizon_day).
- Facts found while planning (measured, from code):
  - Step 1 is already measured in R3: design A 0.4029 → design B G5 0.3924.
    No new run is needed.
  - G3 already holds the SPEC step-3 encodings: `sales_dow_mean_4w`
    (weekday profile), `sales_mean_{7..56}` (store × family level),
    `sales_zero_rate_*`, `sales_days_since_sale`. Step 3 as written in SPEC
    adds nothing new (see Needs your input).
  - `tuning/optuna_runner.py` passes `model_name` / `model_family` strings
    to `log_metrics` (SPEC's known crash), and it is MLflow-coupled.
  - Ridge G5 and LightGBM G5 predictions already exist per row, so the
    step-5 average needs no retraining.

## Scope

In scope:

- Step 1: table row from R3 numbers (no run).
- Step 2: zero-sales rule as post-processing, cutoff-safe, N chosen on
  folds 1–4.
- Step 3 (stretch): new cutoff-safe encodings as group G6, retrain LightGBM.
- Step 4 (stretch): fix the Optuna runner, tune LightGBM on folds 1–4.
- Step 5 (stretch): Ridge + LightGBM average, fixed weights.
- Runner `favorita.experiments.r4_ablation` writing `artifacts/r4/`.
- Notebook 03 sections "R4 ablation" (+ tuning, ensemble if kept); README
  ablation table and a "how steps were chosen" note.

Out of scope:

- New model families, XGBoost/CatBoost (R7 removes them).
- SHAP, error analysis (R5), CLI/API (R9). R9 consumes the final model
  config from this plan's result, nothing more.
- Kaggle submission.

## Approach

Rules for every step (these protect the reported numbers):

- A step is compared with the previous kept step, on the same 5 folds and
  the same 26,730 rows per fold (row-parity assert, as in R3).
- Anything with a free choice (N for the zero rule, Optuna params, ensemble
  weight) is chosen on folds 1–4 only. Fold 5 is reported separately as the
  untouched check, and the table marks folds 1–4 as "used for selection".
- Kept = lower 5-fold mean RMSLE than the previous kept step by more than
  the tie band (see Needs your input) and not worse on fold 5.
- Post-processing steps (2, 5) read `artifacts/r3/predictions.parquet` or the
  new step's predictions; they never retrain.

Phases (team roles: Lead = main thread, Test-author, Builder, Reviewer,
Skeptic; one phase = one commit after `uv run pytest -q` passes):

0. Branch `feat/r4-measured-improvement` from `feat/r3-honest-results`.
1. Contracts and red tests (Test-author, `tests/` only):
   - zero rule: changing any `sales` after `train_end` leaves the mask
     unchanged; a series with sales on the cutoff day is never zeroed; a
     series with N zero days before the cutoff predicts exactly 0.
   - ensemble: averages in `log1p` space; mismatched keys (fold, date,
     store, family) raise instead of silently dropping rows.
   - Optuna: objective on a tiny synthetic panel completes trial 0 and logs
     only numeric metrics (string fields go to params/tags).
   - ablation table: columns, delta signs, "kept" logic, fold-5 column.
2. Step 2 zero-sales rule (Builder): `models/postprocess.py`
   `zero_recent_sales(pred, sales_history, cutoff, n_days)`; pick N from
   {7, 14, 28, 56} on folds 1–4; apply to v1 predictions.
3. Runner `experiments/r4_ablation.py` (Builder): reuses R3 `_build` /
   `_fit` / `summarise`; writes `ablation.csv`, `fold_metrics.csv`,
   `predictions.parquet`; `--quick` and `--steps` flags; R3 rows read from
   `artifacts/r3` with a check that they exist. Steps 1–2 done here =
   SPEC-required part complete. Checkpoint: report to the user.
4. Step 5 ensemble (cheap, post-hoc): mean of `log1p` predictions of Ridge
   G5 and the current best LightGBM, weight 0.5 fixed (no weight search).
5. Step 3 encodings (only if approved, see Needs your input): G6 retrain.
6. Step 4 Optuna: fix `optuna_runner.py` (numeric metrics only, MLflow
   optional), objective = mean RMSLE on folds 1–4 with feature frames built
   once per fold and cached; budget 30 trials or 45 min, whichever first;
   refit best params, score all 5 folds.
   Re-run step 5 on top if step 4 is kept.
7. Notebook 03 sections + README table (Builder), fresh-kernel run.
8. Review (Reviewer + Skeptic in parallel): Skeptic recomputes every
   table number from `artifacts/r4/predictions.parquet` and checks that no
   selection used fold 5; then commits per phase.

Order rationale: cheap post-hoc steps (2, 5) first so the required part
and one stretch result land early; expensive retrains (3, 4) last, so the
slip order in SPEC can cut them without losing anything.

## Contracts (Lead, 2026-12-10)

Prediction tables have the R3 schema: `fold_id, model_name, date,
store_nbr, family, y_true, y_pred, y_pred_clipped, horizon_day`.
Key = `(fold_id, date, store_nbr, family)`.

1. `favorita.models.postprocess.zero_recent_sales(predictions, sales_df,
   train_end, n_days, model_name=None) -> DataFrame`
   - `sales_df` is the raw train frame (`date, store_nbr, family, sales`);
     only rows with `date <= train_end` are read.
   - A series is zeroed when it has at least one row in
     `(train_end - n_days, train_end]` and every such row has `sales == 0`.
     Its `y_pred` and `y_pred_clipped` become exactly 0.0; other rows are
     unchanged. A series with no row in that window is never zeroed.
   - Returns a copy (input untouched); `model_name` replaces the column
     when given. `n_days < 1` raises ValueError.
2. `favorita.models.postprocess.choose_zero_window(predictions, sales_df,
   folds, candidates=(7, 14, 28, 56), selection_folds=(1, 2, 3, 4)) -> int`
   - `predictions` holds one model; `folds` is `build_validation_folds`
     output (`fold_id, train_end, ...`). Applies the rule per fold with that
     fold's `train_end`, returns the candidate with the lowest mean
     per-fold RMSLE (on `y_pred_clipped`) over `selection_folds` only;
     ties → the smaller window. Folds outside the selection never change
     the answer.
3. `favorita.models.postprocess.log_average(a, b, weight=0.5,
   model_name="ensemble") -> DataFrame`
   - `y_pred = y_pred_clipped = expm1(w*log1p(a) + (1-w)*log1p(b))` on the
     clipped (>= 0) predictions of `a` and `b`.
   - Raises ValueError when key sets differ, keys are duplicated, or
     `y_true` disagrees on a key. Keeps `horizon_day` and `y_true`.
     `weight` outside [0, 1] raises.
4. G6 encodings: `build_fold_dataset(..., design="direct",
   encodings=True)` adds `sales_ly` (series sales on target date − 364
   days), `sales_ly_mean_7` (mean over target date − 367 .. − 361),
   `family_mean_28` (mean of `sales_mean_28` over every store's series of
   that family, as of the cutoff), `store_mean_28` (same over every family
   of that store). NaN when the history does not reach back. Default
   `encodings=False` keeps the R3 columns exactly. Changing any `sales`
   after `train_end` leaves every G6 value of that fold unchanged (train
   and valid rows). `r3_results.FEATURE_GROUPS` is unchanged; G6 lives in
   `r4_ablation.G6_COLUMNS`.
5. `favorita.tuning.tune_lightgbm(fold_data, columns, base_params,
   n_trials, timeout=None, seed=42, search_space=None) -> optuna.Study`
   - `fold_data`: list of `(fold_row, train_df, valid_df)`; objective =
     mean RMSLE over them via `pipeline.run_fold`; no MLflow.
   - `run_optuna_study`: `tracker.log_metrics` receives only numeric
     (int/float, not bool) values; string fields no longer crash trial 0.
6. `favorita.experiments.r4_ablation.ablation_table(fold_metrics, steps,
   v1="lightgbm_G5", tie=0.002, holdout_fold=5) -> DataFrame`
   - `fold_metrics`: rows `model_name, model_family, fold_id, rmsle`
     (baselines included); `steps`: ordered `[(step_label, model_name)]`,
     the first is the starting point.
   - Columns: `step, model_name, rmsle_mean, rmsle_std, rmsle_min,
     rmsle_max, rmsle_holdout, delta_vs_v1, delta_vs_best_baseline,
     delta_vs_previous_kept, kept`. Deltas are `this − reference`
     (negative = better). The first step is kept. Step i is kept when
     `rmsle_mean < previous_kept.rmsle_mean − tie` and `rmsle_holdout <=
     previous_kept.rmsle_holdout`. Best baseline = lowest mean among
     `model_family == "baseline"`.

## Risks And Recovery

- Selection on validation inflates gains → choices on folds 1–4 only, fold 5
  shown separately; a gain that vanishes on fold 5 is "not kept".
- Zero rule hurts new or restocking series → only series with sales history
  before the cutoff and all-zero last N days; the table shows the effect.
- Optuna too slow (≈ 60–100 s per 4-fold trial, inferred from R3's 690 s)
  → cap trials and wall time; `--quick` while iterating.
- Optuna gain is within fold noise (R3 std 0.0089) → tie band applies,
  reported as "not kept".
- R3 artifacts are gitignored and can go stale (`R3_REUSE` follow-up) →
  runner re-runs the R3 v1 model if the CSV is missing; it records the
  source run timestamp in `ablation.csv`.
- Rollback: every phase is one commit on the feature branch.

## Progress

Handoff note (2026-12-10, session paused for token budget):

- Branch `feat/r4-measured-improvement` (from `feat/r3-honest-results`);
  plan committed as 6fc55d0. Baseline before R4: 58 tests pass.
- Red tests written, NOT committed (commit only when green):
  `tests/test_postprocess.py`, `tests/test_g6_encodings.py`,
  `tests/test_tuning.py`, `tests/test_r4_ablation.py` (27 new, all red for
  missing code; the Optuna one fails on the real string-metrics bug).
- At pause, two Builder subagents were running in parallel, results
  unknown: Builder A → `models/postprocess.py`,
  `experiments/r4_ablation.py`; Builder B → G6 in `features/direct.py` and
  `presets.py` (`encodings=True`), `tuning/optuna_runner.py` +
  `tune_lightgbm`. On resume: `git status` and `uv run pytest -q` show
  how far they got; finish whatever is red against the Contracts.
- Update: Builder B finished (G6 in `direct.py`/`presets.py`,
  `tune_lightgbm` + `default_lightgbm_space`, `run_optuna_study` fix;
  non-numeric fields go to `log_params`). pytest then: 79 passed, 6 failed,
  all `ModuleNotFoundError: favorita.experiments.r4_ablation` (Builder A's
  module, still running). Not measured: G6 memory/runtime on real data.
- Update: Builder A finished (`models/postprocess.py`,
  `experiments/r4_ablation.py`). Lead verified `uv run pytest -q` → 85
  passed; phases 1–3 committed. Quick smoke (2 folds, n-trials 2) ran end
  to end in 39 s (after r3 `--quick` 86 s); outputs in the scratchpad only.
  Smoke numbers are not results (2 folds, 100 trees).
- OPEN (fix before the full run): in the smoke run v1 was "not kept" vs
  design A, so later steps chained from A. SPEC R4 defines improvement vs
  v1. Lead plan: design A row is shown for reference only; the chain and
  `kept` logic start at v1 (`lightgbm_G5`). Needs a test change in
  `tests/test_r4_ablation.py` + runner change.
- Runner extras (Builder A): own `_build_direct` wrapper calling
  `build_fold_dataset(..., encodings=True)`; raises if R3 folds, windows or
  `n_cutoffs` differ; names `lightgbm_G6`, `lightgbm_{G5|G6}_optuna`,
  `ensemble_ridge_G5_<base>`, `_zero{N}` suffix when the rule is kept.
- Do not stage `notebooks/01_*` or `notebooks/02_*` (unrelated local edits;
  02 is only a kernel-name change).
- Next after green: commit phases 1–3 (`feat(postprocess)`,
  `feat(features)`, `fix(tuning)`, `feat(experiments)`), smoke run
  (r3_results `--quick --out <scratch>/r3q`, then r4_ablation `--quick
  --r3-dir <scratch>/r3q --n-trials 2`), then the full run
  `uv run python -m favorita.experiments.r4_ablation` (needs
  `artifacts/r3` from the full R3 run; Optuna capped at 30 trials / 45 min),
  checkpoint report to the user, then phases 7–8.

- [x] 0. Branch
- Update (resume): OPEN item fixed in c542a9c: `ablation_table(...,
  reference=...)`; design A is a reference row (never kept, never the
  previous kept step), the chain starts at v1. 86 tests pass. Full run
  started: `uv run python -m favorita.experiments.r4_ablation` →
  `artifacts/r4/`.

- Update: full run done (3226 s; Optuna 23 trials in 2887 s, stopped by
  the 45 min cap). 5 folds x 15 days, 2017-06-02 -> 2017-08-15, baseline
  `log_weekday_profile` 0.4348. Mean RMSLE (fold 5): v1 0.3924 (0.4065);
  zero rule N=28 0.3934 (0.4117) not kept; G6 0.3916 (0.4058) not kept,
  -0.0007 is inside the 0.002 tie band; Optuna on G5 0.3880 (0.4019) kept,
  -0.0044 vs v1; Ridge+LightGBM log average 0.4008 (0.4367) not kept.
  Lead recomputed all 25 (model, fold) RMSLE values from
  `artifacts/r4/predictions.parquet`: max abs diff 0.0, 133,650 rows per
  model. Checkpoint reported to the user. Next: phases 7-8.

- [x] 1. Contracts and red tests
- [x] 2. Zero-sales rule (step 2)
- [x] 3. R4 runner with steps 1–2
- [x] 4. Ensemble (step 5): not kept
- [x] 5. Encodings G6 (step 3): not kept
- [x] 6. Optuna fix and tuning (step 4): kept
- Update (phase 7-8): notebook 03 section 8 and README R4 table added
  (64ffd1b). Reviewer: no blocking issue. Skeptic: headline numbers matched,
  but the Optuna refit dropped `bagging_freq=1` (constants are not in
  `study.best_params`), so the refit was not the tuned model; zero-rule
  counts in the docs were off (my probe counted rows v1 already predicted
  as 0). Fixed in 2a46a89 (`best_lightgbm_params`, refit-vs-trial check,
  G6 guard raises ValueError), full run repeated, docs corrected.

- [x] 7. Notebook 03 + README
- [x] 8. Review and commits

## Decisions

- 2026-12-10 (auto): step 1 reuses the R3 numbers — same folds, same code;
  a re-run would only add a second source for the same number.
- 2026-12-10 (auto): zero rule and ensemble are post-processing on saved
  predictions — no retrain, one source of truth for the base model.
- 2026-12-10 (auto): ensemble averages in `log1p` space with a fixed 0.5
  weight — RMSLE is an error on the log scale, and a fixed weight leaves
  nothing to overfit.
- 2026-12-10 (auto): free choices made on folds 1–4, fold 5 reported
  separately — avoids picking N or params on the numbers we then report.
- 2026-12-10 (auto): MLflow optional in the Optuna runner; CSV is the
  record (same as R3).

## Needs your input

- 2026-12-10 (auto, Builder B): G6 values read from the masked sales
  matrix; days before the panel start → NaN; `sales_ly_mean_7` = mean of
  observed days only (NaN if none); assertion `horizon < 361` guarantees
  last-year days fall before the cutoff.
- 2026-12-10 (auto, Builder B): `family_mean_28` / `store_mean_28` =
  NaN-skipping mean of `stats["mean_28"][ci]` over series active at the
  cutoff (matches the test's groupby).
- 2026-12-10 (auto, Builder B): `encodings=True` with design `long_lag`
  raises ValueError; `encodings=False` leaves R3 columns unchanged.
- 2026-12-10 (auto, Builder B): `run_optuna_study` sends non-numeric fields
  to `log_params` (not tags: the run already tags model_name/family at
  `start_run`); `log_metrics` gets real numbers only, bools excluded.
- 2026-12-10 (auto, Builder B): `tune_lightgbm` sets optuna logging to
  WARNING and restores it, prints one line per trial, stores per-fold RMSLE
  in `user_attrs["fold_rmsle"]`, names trials `lightgbm_trial_{n}`, and
  takes an extra `target_col="sales"` kwarg (not in the contract). Default
  space (`default_lightgbm_space`): num_leaves 15–255, learning_rate
  0.02–0.1, min_child_samples 10–200, feature_fraction and
  bagging_fraction 0.5–1.0 (bagging_freq 1), lambda_l2 1e-3–10.
- 2026-12-10 (user): plan approved; kept = lower 5-fold mean by more than
  0.002 and not worse on fold 5 (b); step 3 = new G6 encodings (b);
  Optuna 30 trials / 45 min cap (a).

## Needs your input

- [x] 2026-12-10 — "Kept" threshold? Options: (a) any lower mean (SPEC
  text); (b) lower by more than 0.002 and not worse on fold 5; (c) the R1
  tie band 0.005. Recommend (b): R3 std across folds is 0.0089, so (a)
  keeps noise, and (c) would reject most realistic single-step gains.
  This changes an acceptance rule, so it is yours. Blocks: phase 1 tests.
- [x] 2026-12-10 — Step 3 content? (answered: b) G3 already holds the store × family mean
  and weekday profile that SPEC lists. Options: (a) mark step 3 "covered
  by G3" with no run; (b) add new cutoff-safe encodings as G6: same
  weekday last year (date − 364, always before the cutoff), family mean
  across all stores and store total, both as of the cutoff; (c) skip
  step 3. Recommend (b) if day 2 is on schedule, else (a): last-year
  seasonality is the one signal the model has not seen. Blocks: phase 5.
- [x] 2026-12-10 — Optuna budget? (answered: a) Options: (a) 30 trials / 45 min cap;
  (b) 100 trials overnight. Recommend (a): the gain is likely near the fold
  noise, and R9 needs the time. Blocks: phase 6.

## Validation

- Focused proof: new tests pass (zero-rule cutoff safety, ensemble key
  alignment, Optuna trial 0, ablation logic);
  `uv run python -m favorita.experiments.r4_ablation --quick` completes.
- End-to-end proof: full run; the v1 row equals R3's 0.3924 (same source);
  row parity across all steps; Skeptic recomputes every number from
  `artifacts/r4/predictions.parquet` with zero difference; notebook 03 runs
  on a fresh kernel; README numbers match `artifacts/r4/ablation.csv`.
- Done command: `uv run pytest -q`

## Result

Validation: 5 folds x 15 days, 2017-06-02 -> 2017-08-15, 26,730 rows per
fold; best baseline `log_weekday_profile` 0.4348; selection on folds 1-4,
fold 5 used only as the holdout keep gate.

| Step | Mean RMSLE | Fold 5 | vs v1 | Kept |
|---|---:|---:|---:|:---:|
| reference: design A | 0.4029 | 0.4067 | +0.0105 | - |
| 1. v1 (design B, G5) | 0.3924 | 0.4065 | 0 | yes |
| 2. zero rule N=28 | 0.3934 | 0.4117 | +0.0010 | no |
| 3. G6 encodings | 0.3916 | 0.4058 | -0.0007 | no |
| 4. Optuna (21 trials, G5) | 0.3881 | 0.4030 | -0.0043 | yes |
| 5. Ridge + LightGBM log average | 0.4010 | 0.4378 | +0.0086 | no |

Final model for R9: LightGBM design B, G5, `refit_params` in
`artifacts/r4/best_params.json` (-10.8% vs baseline). Refit equals the best
trial on folds 1-4 (difference 0.0). Lead recomputed all 20 R4 (model,
fold) scores from `artifacts/r4/predictions.parquet`: max diff 0.0.

Follow-ups (not done):
- Test that `r4_ablation.run` passes only the selection folds to
  `tune_lightgbm` (today guaranteed by construction, untested).
- `best_params.json` lives in gitignored `artifacts/r4`; R9 needs a
  committed copy of the final parameters.
