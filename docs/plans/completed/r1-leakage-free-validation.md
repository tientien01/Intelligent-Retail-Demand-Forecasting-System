# Execution Plan: R1 leakage-free 15-day validation (with R8)

Date: 2026-12-10

## Status

Completed

## Outcome

Validation features for a fold use only sales and transactions dated on or
before that fold's `train_end`. Two designs, A (long lags) and B
(cutoff-anchored direct), run on the same 5 folds with the same LightGBM
settings; the report names the better one, its RMSLE, the per-fold spread,
RMSLE by horizon day, and every baseline. `tests/test_leakage.py` passes for
both designs with the `xfail` marker removed. R8 domain fixes land in the
same work, each with a toy-frame unit test.

## Context

- SPEC.md: "Known defect", R1, R8 ("done together with R1"), R3 (lag
  baseline fix, folds 2017-06-02 → 2017-08-15), R4 (B vs A is ablation step 1),
  R9 (the chosen design feeds `predict --cutoff`).
- CLAUDE.md: no leakage; every score names its baseline and validation
  window; `uv run pytest -q` before every commit.
- R2 result (docs/plans/completed/r2-leakage-regression-test.md): 21 columns
  leak today; `build_fold_features` (presets.py:51) is the entry point.
- Code facts (Architect scout, 2026-12-10):
  - Features are built on the full panel, folds sliced afterwards
    (pipeline.py:106-139, validation/contracts.py:81-83).
  - `shift`/`rolling` count rows, not calendar days (history.py:96-130,
    external.py:112-134); train.csv has no Dec 25, transactions skip
    closed days.
  - Oil uses same-day `dcoilwtico` and rolling stats inside the window
    (external.py:75-109); oil.csv runs to 2017-08-31. Holidays, promo
    history and `days_to_holiday` use only known-in-advance data.
  - Payday uses days 15 and 31 (calendar.py:28); holidays keep
    `transferred == True` rows and mix Events with holidays (external.py:17-72).
  - Baselines fit only on train rows (basline.py:374-382), but
    `predict_lag` falls back to the global mean past `lag_days`
    (basline.py:175-185).
  - Data: 3,000,888 rows, 1782 series, 2013-01-01 → 2017-08-15. One
    cutoff of design B = 26,730 rows; 52 weekly cutoffs ≈ 1.4M rows,
    ≈ 330 MB at 60 float32 features; LightGBM 500 trees ≈ 1–3 min per fold.

## Scope

In scope:

- R8: daily grid for series and transactions, payday, holiday filtering
  (transferred, Events, regional/local), oil daily forward-fill,
  `add_low_demand_features` moved from notebook 02 into `src/` (cutoff-safe).
- Design A and design B feature builders; `build_fold_features` dispatches
  on `design`.
- Fold loop accepts a per-fold data builder; prediction table gets
  `horizon_day`.
- Lag baseline fix (R3 first item), so the A vs B report names honest
  baselines.
- One reproducible run comparing A and B; results saved under `artifacts/`
  (gitignored) and summarised in this plan's Result.
- README paragraph on the validation method (R1 acceptance).

Out of scope:

- R3 results table and notebook 03 rework (next plan), XGBoost/CatBoost
  `log_target`, Optuna fix, zero-sales rule (R4 step 2), R9 CLI/API.
- Deleting `features/builder.py` (R7).

## Approach

Team mode, high risk tier: Test-author writes the acceptance tests first
(Builder may not edit them), Builder implements, Verifier runs, then an
independent Reviewer and a Skeptic review the branch before merge.

Phase 0. Branch `feat/r1-leakage-free-validation` from `feat/r2-leakage-test`.

Phase 1. Acceptance tests first (Test-author, from SPEC only):
- `test_leakage.py` parametrized over `design in {"long_lag", "direct"}`,
  `xfail` removed; also perturbs oil after `train_end` (if Q2 = mask).
- Guard test perturbs `[train_end − 20, train_end]` so it holds for
  design A, whose shortest lag is 16 days.
- Design B: `h` in 1..15, `h == (date − cutoff).days`, one row per
  series × h; every training cutoff c has `c + 15 ≤ train_end`; features
  for cutoff c do not change when data after c is perturbed.
- Design A: every sales/transaction lag and window ends ≥ `min_lag` days
  before the target; features equal on masked vs unmasked panels for rows
  up to `train_end + 15`.
- R8 toy frames: payday in a 30-day month and February; a transferred
  holiday; a regional holiday on a store outside the region; a series
  with a missing date (lag counts calendar days); an oil weekend.
- Lag baseline: `lag_7` on forecast day 10 uses the latest same-weekday
  value on or before the cutoff, not the global mean.

Phase 2. R8 and the daily grid (Builder):
- `features/grid.py`: `to_daily_grid(df, keys, value_cols)`,
  `mask_after(df, cutoff, cols)`.
- Fix payday, holidays, oil in `calendar.py` / `external.py`.

Phase 3. Design A (`features/long_lag.py`):
`build_long_lag_features(df, *, min_lag=16, lags=(16, 21, 28, 35, 42, 364),
windows=(7, 14, 28, 56), ...)`; every window starts at `shift(min_lag)` on
the daily grid; transaction lags also ≥ `min_lag`. Provably cutoff-safe, so
built once and checked by the masked-vs-unmasked test.

Phase 4. Design B (`features/direct.py`):
- `training_cutoffs(train_end, n=52, step=7, horizon=15)`.
- `build_asof_features(df, cutoff, horizon=15, ...)`: per series × target
  date: `cutoff`, `h`, as-of history (last value, mean/std/zero rate over
  7/14/28/56 days, same-weekday mean of the last 4 weeks, days since last
  sale, store transactions mean) plus target-date calendar, holidays,
  store metadata and promo.
- `build_direct_frame(df, cutoffs, ...)`; per-cutoff frames cached and
  shared across folds (each depends only on data up to its cutoff).

Phase 5. Wiring:
- `build_fold_features(df, train_end, *, design, ...)` dispatches; both
  designs mask sales/transactions (and oil if Q2) after `train_end`.
- `run_model_across_folds(..., fold_data_fn=None)`; default keeps
  `get_fold_data`. Baselines keep receiving raw panel slices.
- Add `horizon_day` to predictions. Fix `predict_lag` (basline.py:175-185).

Phase 6. Measure (Verifier): `uv run python -m favorita.experiments.r1_designs`
runs all baselines, A and B on the 5 folds (2017-06-02 → 2017-08-15),
LightGBM `n_estimators=500, learning_rate=0.05, num_leaves=31, seed=42,
n_jobs=8`, `log_target=True`, both designs trained on the same last 52
weeks of target dates. Output: mean RMSLE ± fold std, RMSLE by horizon
day, delta vs best baseline.

Phase 7. README paragraph on the validation design; independent review
(Reviewer + Skeptic, at most two fix rounds); commit per phase.

## Interface contract

Fixed by the Lead before tests are written. Test-author and Builder both
work from this section; a change goes through the Lead.

`favorita.features.grid`
- `to_daily_grid(df, keys, value_cols, date_col="date", end=None) -> DataFrame`:
  for each key group, one row per calendar day from the group's first date
  to `end` (default: max date of `df`); returns keys + date + value_cols;
  inserted days have NaN values. Input is not modified.
- `mask_after(df, cutoff, cols, date_col="date") -> DataFrame`: copy with
  `cols` set to NaN on rows dated after `cutoff`. Input is not modified.

`favorita.features.calendar.add_calendar_features(df)`
- `is_payday` is 1 on day 15 and on the last day of every month, else 0.

`favorita.features.external.add_holiday_features(df, holidays_df)`
(`df` has `date`, `onpromotion`, and may have `city`, `state`)
- Rows with `transferred == True` are dropped; `Work Day` rows are ignored.
- `Holiday`, `Transfer`, `Bridge`, `Additional` count as holidays; `Event`
  rows set `is_event` (1/0) and do not count as holidays.
- `is_national_holiday`; `is_regional_holiday` only where the row's `state`
  equals `locale_name`; `is_local_holiday` only where `city` equals
  `locale_name`; `is_holiday` = any of the three for that row's store.
- Keeps `holiday_x_onpromotion` and `days_to_holiday`.

`favorita.features.external.add_oil_features(df, oil_df, cutoff=None)`
- Oil is reindexed to every calendar day and forward-filled before any
  lag or rolling stat, so a Saturday gets Friday's price.
- With `cutoff`, oil prices dated after `cutoff` are replaced by the last
  price on or before `cutoff` before features are computed.
- Columns: `dcoilwtico`, `oil_lag_1`, `oil_lag_7`, `oil_change_1`,
  `oil_roll_mean_7`, `oil_roll_mean_28` (calendar days).

`favorita.features.external.add_transaction_features(df, transactions_df)`
- Lags and rolling windows count calendar days (a closed store day is a
  missing day, not skipped).

`favorita.features.long_lag` (design A)
- `build_long_lag_features(df, *, min_lag=16, lags=(16, 21, 28, 35, 42, 364),
  windows=(7, 14, 28, 56), stores_df=None, holidays_df=None, oil_df=None,
  transactions_df=None) -> DataFrame`: one row per input row, sorted by
  `date, store_nbr, family`, input columns kept (`sales`, `onpromotion`).
- `sales_lag_{k}` = the same series' sales exactly k calendar days earlier
  (NaN if that day is absent).
- Every history feature of a row dated d depends only on sales,
  transactions and oil dated on or before d − `min_lag`.

`favorita.features.direct` (design B)
- `training_cutoffs(train_end, n_cutoffs=52, step_days=7, horizon=15) ->
  list[pd.Timestamp]`: ascending, `n_cutoffs` long, `step_days` apart, the
  last one equals `train_end − horizon` days.
- `build_asof_features(df, cutoff, *, horizon=15, stores_df=None,
  holidays_df=None, oil_df=None, transactions_df=None) -> DataFrame`: one
  row per series with any row dated ≤ `cutoff`, times h = 1..horizon.
  Columns: `date` (= cutoff + h days), `store_nbr`, `family`, `cutoff`,
  `h`, `sales` (actual for that date, NaN if absent), `onpromotion`
  (target date's value, 0 if absent), plus features. Features depend only
  on sales, transactions and oil dated ≤ `cutoff`, and on calendar,
  holidays, store metadata and promotions of the target date.
- `build_direct_frame(df, cutoffs, **kwargs) -> DataFrame`: concatenation
  of `build_asof_features` over `cutoffs`.

`favorita.features.presets`
- `build_fold_features(df, train_end, *, design="direct", horizon=15,
  stores_df=None, holidays_df=None, oil_df=None, transactions_df=None)
  -> DataFrame`: contains every (series, date) of `df` with
  `train_end < date ≤ train_end + horizon`, with `date`, `store_nbr`,
  `family`, `sales`. `design` is `"long_lag"` or `"direct"`, else
  `ValueError`.
- `build_fold_dataset(df, fold, *, design, n_cutoffs=52, step_days=7,
  horizon=15, stores_df=None, holidays_df=None, oil_df=None,
  transactions_df=None) -> tuple[DataFrame, DataFrame, list[str]]`:
  `fold` is a row of `build_validation_folds`. Returns `(train_df,
  valid_df, feature_columns)`; train rows have target dates ≤
  `fold.train_end` and non-null `sales`; valid rows are dated in
  `[valid_start, valid_end]`; `feature_columns` never contains `sales`,
  `date` or `cutoff`.

`favorita.pipeline.run_model_across_folds(df, fold_table, feature_columns,
target_col, model_config, fold_data_fn=None)`
- `fold_data_fn(fold_row) -> (train_df, valid_df)` replaces `get_fold_data`
  when given. The prediction table has `horizon_day` =
  `(date − train_end).days` (1..15).

`favorita.models.basline.predict_lag(train_df, valid_df, target_col, lag_days)`
- With cutoff = max train date and h = (date − cutoff).days, the source
  date is `date − lag_days · ceil(h / lag_days)`: the latest same-phase
  value on or before the cutoff. Global mean only if that value is missing.

`favorita.experiments.r1_designs` (run with `uv run python -m ...`)
- Reads raw CSVs from `--data-dir` (default `data/raw`, relative to the
  repo root, not `config.PROJECT_ROOT`), runs baselines, design A and
  design B, writes `artifacts/r1/` CSVs and prints the summary tables.

Contract clarifications after phase 1 (Lead, 2026-12-10):
- `add_transaction_features` keeps the names `transactions_lag_<k>`
  (calendar-day lags) and `transactions_roll_mean_7`.
- `run_model_across_folds` keeps returning `(predictions, fold_metrics)`.
- Design A in `build_fold_dataset`: train rows are target dates in
  `(first_cutoff, train_end]` with `first_cutoff = training_cutoffs(...)[0]`,
  i.e. the same target-date span as design B.
- Design A has no same-day oil column; every oil feature is lagged ≥
  `min_lag` days.
- `favorita.features` re-exports `build_fold_features` and
  `build_fold_dataset` from `presets`.

## Risks And Recovery

- Rolling without the daily grid silently brings back row-based lags →
  the missing-date toy test fails.
- Design B training labels after `train_end` → cutoff-range test.
- Design B memory with daily cutoffs → weekly cutoffs; float32.
- Ridge on NaN-heavy design B columns → its pipeline already imputes;
  Ridge is not part of the R1 comparison anyway.
- Old notebook outputs (0.377) go stale → R3 reruns notebook 03; README
  keeps 0.377 only in the "what I fixed" note.
- B worse than A → keep A as v1, report B as "not kept" (R4 rule).
- Each phase is its own commit, so any phase can be reverted alone.

## Progress

- [x] 0. Branch
- [x] 1. Acceptance tests (red): 26 failed, 14 passed, all for missing behavior
- [x] 2. Daily grid + R8 fixes
- [x] 3. Design A
- [x] 4. Design B
- [x] 5. Wiring + lag baseline fix
- [x] 6. A vs B measurement
- [x] 7. README paragraph, review, commits

## Decisions

- 2026-12-10 (auto): R8 is done inside R1, as SPEC says; lags are
  rewritten anyway.
- 2026-12-10 (auto): weekly training cutoffs for B, 52 of them — memory
  and runtime fit a laptop; A trains on the same span for a fair
  comparison.
- 2026-12-10 (auto): the comparison script lives in `src/favorita/experiments/`
  so it is reproducible; notebook 03 stays R3's job.

- 2026-12-10 (user): min_lag 16; oil masked after the cutoff (last known
  price); design A built once, proved safe by test; R9 uses the phase 6
  winner, B on a tie within 0.005 RMSLE.
- 2026-12-10 (auto): `add_low_demand_features` is not ported as-is; its
  zero-rate and days-since-last-sale signals are built into both designs
  under the cutoff rule. Porting the linear-only variant moves to R3.
- 2026-12-10 (auto): commits land after the whole suite is green, one
  commit per phase, because the acceptance tests stay red until phase 5.

## Needs your input

- [x] 2026-12-10 — Minimum lag for design A? 15 is the exact bound, SPEC
  says 16. Options: (a) 16; (b) 15. Recommend (a): matches SPEC, one day
  of margin, costs almost nothing. Blocks: phase 3.
- [x] 2026-12-10 — Oil after the cutoff? Options: (a) mask it and use the
  last price known at the cutoff; (b) use Kaggle's future oil prices as
  "known". Recommend (a): in a real forecast oil prices for the next 15
  days are unknown, and SPEC's known-in-advance list does not include oil.
  Blocks: phase 1 (oil perturbation) and phase 2.
- [x] 2026-12-10 — Design A built once vs per fold? Options: (a) once,
  proved safe by the masked-vs-unmasked test; (b) rebuild per fold.
  Recommend (a): same result, 5× cheaper, and SPEC accepts "provably
  cutoff-safe". Blocks: phase 3.
- [x] 2026-12-10 — Which design feeds R9 serving? Recommend: whichever
  wins phase 6; if scores are within 0.005 RMSLE, pick B because its
  "as of cutoff" frame is exactly what `predict --cutoff` needs. Blocks:
  nothing in R1.

## Validation

- Focused proof: `uv run pytest -q tests/test_leakage.py` — both designs
  pass, no `xfail`; R8 and design tests pass.
- End-to-end proof: phase 6 run prints RMSLE per design and baseline on
  folds 2017-06-02 → 2017-08-15, error grows with horizon day for both
  designs (a flat curve would hint at leakage).
- Done command: `uv run pytest -q`

## Result

Run: `uv run python -m favorita.experiments.r1_designs` (5 folds × 15 days,
validation windows 2017-06-02 → 2017-08-15, 26,730 rows per fold, n_cutoffs=52,
500 trees), 262 s on the laptop, outputs in `artifacts/r1/` (gitignored).

| Model | RMSLE | Std | vs seasonal average |
|---|---:|---:|---:|
| LightGBM B (direct) | 0.3924 | 0.0089 | −0.0683 |
| LightGBM A (long lag) | 0.4029 | 0.0220 | −0.0577 |
| seasonal_average (best baseline) | 0.4606 | 0.0413 | – |
| lag_7 / lag_14 / lag_28 | 0.5431 / 0.5456 / 0.5633 | ≈ 0.04 | |
| naive | 0.6200 | 0.0327 | |
| store_family_mean | 0.6867 | 0.0155 | |
| global_mean | 3.3935 | 0.0146 | |

- B wins by 0.0105 (> 0.005 tie band): B is v1 for R4 and feeds R9.
- Error grows with horizon (B: 0.375 on day 1, ≈ 0.40 on days 11–15), the
  expected shape without leakage; the leaked pipeline was flat.
- Tests: 40 passed (`uv run pytest -q`); acceptance tests by the
  Test-author were not edited by the Builder (checksums matched).
- Review: Reviewer found no high/medium issues. Skeptic could not break the
  leakage claim on real data (late-opening stores, dropped transaction rows,
  perturbation after each training cutoff).
- Accepted caveat (Skeptic M1, documented in README): A vs B compares two
  complete designs; B has ≈ 2.1× the training rows and a different feature
  set (no yearly lag), so the gap is not attributable to the lag design alone.
- Follow-ups for R3: pin LightGBM `deterministic=True` and expose `n_jobs`;
  build city/state/type/cluster categories from the full store table;
  `days_to_holiday` counts holidays of any locale; the old `history.py`
  builders (used by notebooks 02/03) still count rows and still leak —
  notebook 03 must move to `build_fold_dataset`; the README's leaked table
  is replaced by the full R3 comparison.
