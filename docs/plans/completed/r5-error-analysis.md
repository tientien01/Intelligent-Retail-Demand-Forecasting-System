# Execution Plan: R5 error analysis

Date: 2026-12-10

## Status

Completed 2026-12-10

## Outcome

`notebooks/04_error_analysis.ipynb` explains where the final model
(`lightgbm_G5_optuna`, mean RMSLE 0.3881 over 5 folds x 15 days,
2017-06-02 -> 2017-08-15; best baseline `log_weekday_profile` 0.4348) fails.
It covers every SPEC R5 bullet, each with one sentence of interpretation,
and ends with 3-5 findings in business terms. 2-3 plots are exported to
`docs/figures/` for R6. Every number comes from tested functions in
`favorita.evaluation.error_analysis`, so an interviewer can trace it.

## Context

- SPEC.md R5 (acceptance list), R6 (needs 2-3 plots from R5), schedule
  slip order (SHAP first, then the holiday/payday breakdown).
- CLAUDE.md: every reported score names its baseline and validation window;
  no leakage (grouping must use only data available at each fold's cutoff).
- Inputs (gitignored, present): `artifacts/r4/predictions.parquet` (R3
  schema, model `lightgbm_G5_optuna`, 133,650 rows), `artifacts/r3/
  predictions.parquet` (baseline rows), `artifacts/models/model.joblib`
  (final model refit on full train, same params), `data/raw/*.csv`.
- Reuse: `features.external.add_store_features` / `add_holiday_features`
  (the model's own holiday definition), `features.calendar` payday rule,
  `validation.folds.build_validation_folds`, `experiments.r1_designs.load_raw`.

## Scope

In scope:

- `src/favorita/evaluation/error_analysis.py` with tests.
- Notebook 04 with the six SPEC sections and the findings.
- `docs/figures/*.png` (small plots, committed).

Out of scope:

- SHAP (first item in the slip order; gain importance is enough).
- README changes (R6).
- Any model change: R5 explains the model, it does not tune it.

## Approach

Contracts (key = `fold_id, date, store_nbr, family`; scores on
`y_pred_clipped`):

1. `rmsle_by(pred, by) -> DataFrame`: one row per group with `rmsle`,
   `n_rows`, `actual_sum`, `pred_sum`, `bias` (pred_sum / actual_sum - 1),
   `sq_err_share` (group's share of total squared log error; sums to 1).
   Sorted by `rmsle` descending. Empty `by` or a missing column raises.
2. `add_day_flags(pred, holidays, stores) -> DataFrame`: adds `is_holiday`,
   `is_event`, `is_payday` and `day_type` (holiday > payday > event >
   normal) using the model's own rules; row count and order unchanged.
3. `add_volume_bucket(pred, sales, folds, window=28) -> DataFrame`: per
   fold, mean daily sales of the series over `(train_end - window,
   train_end]`, bucketed with fixed edges: `zero` (== 0), `<1`, `1-10`,
   `10-100`, `100-1000`, `>=1000`. Changing any sales after `train_end`
   leaves the bucket unchanged (cutoff-safe, no leakage).
4. `compare_models(pred_a, pred_b, by)`: RMSLE of both and the delta per
   group, on the same keys (mismatched keys raise), for baseline context.

Steps (one commit each, after `uv run pytest -q` passes):

1. Plan (this file).
2. Red tests `tests/test_error_analysis.py` (Test-author), then the module
   (Builder) until green.
3. Notebook 04 + figures; fresh-kernel run with `nbconvert --execute`.
4. Review: Skeptic recomputes the headline numbers from the parquet files
   independently of the module; fixes; plan to completed.

## Risks And Recovery

- Bucketing by future volume would leak -> buckets use only pre-cutoff
  sales, pinned by a test.
- Gain importance comes from the full-train refit, not the fold models ->
  the notebook says so; params and features are identical.
- Small groups give noisy RMSLE -> every table shows `n_rows`; holidays in
  the window are few, so that section states its sample size.
- Rollback: one commit per step on `feat/r5-error-analysis`.

## Progress

- [x] 1. Plan (ec5ffc0)
- [x] 2. Tests + module (371c24c): 16 new tests, 139 pass
- [x] 3. Notebook 04 + figures (93aad23): fresh-kernel nbconvert run, 3 PNGs
- [x] 4. Skeptic review (a6bad0e): numbers confirmed; low-volume example
  re-picked (in the 1-10 bucket in every fold), two overstated sentences fixed

## Decisions

- 2026-12-10 (auto): R5 before R6 — R6 needs R5's plots.
- 2026-12-10 (auto): no SHAP — first item in SPEC's slip order; gain
  importance meets the acceptance check.
- 2026-12-10 (auto): low-volume example = series in the 1-10 bucket in all
  5 folds with RMSLE closest to the median — the Skeptic found the first pick
  (store 50 AUTOMOTIVE) was 10-100 in 3 of 5 folds.
- 2026-12-10 (auto): fixed volume-bucket edges instead of quantiles — the
  edges read as business units and need no fitting.

## Needs your input

- (none)

## Validation

- Focused proof: `uv run pytest -q tests/test_error_analysis.py`.
- End-to-end proof: notebook 04 runs top to bottom in a fresh kernel; the
  Skeptic's independent overall RMSLE matches 0.3881.
- Done command: `uv run pytest -q`.

## Result

Measured on 5 folds x 15 days (2017-06-02 -> 2017-08-15), model
`lightgbm_G5_optuna` vs baseline `log_weekday_profile`; the Skeptic
recomputed every number from the parquet files without the new module.

- Overall: 0.3881 vs 0.4348 (mean of folds), 0.388 vs 0.437 pooled.
- Volume drives error: the 1-10 units/day bucket is 22% of rows and 50% of
  squared log error (RMSLE 0.587, bias -28%); >=100/day is 38% of rows, 10%.
- Seasonal blind spot: SCHOOL AND OFFICE SUPPLIES forecast at ~25% of actual
  volume (back-to-school), still 0.38 better than the baseline.
- Horizon: 0.370 (days 1-2) -> 0.402 (day 12); lead over baseline 0.040-0.064
  on every day.
- Holidays 0.427 vs normal 0.387; 1,782 of 2,739 holiday rows are one date.
- Gain: `sales_mean_7` 59%, sales-history features 97%.

Limits: gain importance is from the full-train refit, not the fold models;
no SHAP; holiday evidence rests mostly on 2017-08-11; no Event day in window.
Follow-up: R6 README uses `docs/figures/r5_*.png` and the findings cell.
