# Execution Plan: R2 leakage regression test

Date: 2026-12-10

## Status

Completed

## Outcome

A pytest test that changes every `sales` and `transactions` value after a
fold's `train_end` and asserts that the features of that fold's validation
rows do not change. It fails on the current feature pipeline (proving the
leakage described in SPEC.md) and will pass once R1 is done.

## Context

- SPEC.md, "Known defect" and R2 (acceptance check), R1 (what "cutoff-safe"
  means: sales, transactions and their derivatives after `train_end` are
  unknown; calendar, holidays, store metadata and `onpromotion` are known).
- CLAUDE.md: `uv run pytest -q` must pass before any commit; no leakage.
- `src/favorita/features/presets.py:18` `build_common_features` builds every
  feature on the full panel, with no notion of a cutoff.
- `src/favorita/features/history.py:68` `sales_lag_*` / `sales_roll_*` use
  `shift(1)` on the full panel, so validation days 2..15 read validation sales.
- `src/favorita/features/external.py:112` `transactions_lag_*` and
  `transactions_roll_mean_7` have the same problem.
- `src/favorita/validation/contracts.py:16` `build_validation_folds` gives
  `train_end`, `valid_start`, `valid_end` per fold.
- No function today builds features "for a fold"; the pipeline slices an
  already-built feature table (`pipeline.py:121`).

## Scope

In scope:

- New entry point `build_fold_features(...)` in `src/favorita/features/`
  whose signature takes the cutoff (`train_end`). For R2 its body only
  reproduces today's behavior (build on the full panel, return the rows);
  R1 replaces the body. This gives the test a stable target that fails by
  assertion, not by `ImportError`.
- `tests/test_leakage.py` with a small synthetic panel (no real data, so it
  runs in CI and in a few seconds).
- A guard test that proves the leakage test is not vacuous.

Out of scope:

- Fixing the leakage (that is R1, designs A and B).
- Wiring `build_fold_features` into `pipeline.py` or the notebooks (R1).
- Oil price leakage (see "Needs your input").

## Approach

1. Branch `feat/r2-leakage-test` from `chore/cv-cleanup` (never `main`).
2. Add `build_fold_features(df, train_end, *, stores_df=None,
   holidays_df=None, oil_df=None, transactions_df=None) -> pd.DataFrame`
   in `src/favorita/features/presets.py`, exported from `features/__init__.py`.
   Body for now: `build_common_features(...)` on the full input. Docstring
   states the contract: output for rows after `train_end` must depend only
   on data dated on or before `train_end`.
3. Fixture in `tests/test_leakage.py`: 2 stores x 2 families x 60 days of
   deterministic synthetic `sales` (weekly pattern + noise from a fixed
   seed), `onpromotion`, and a matching `transactions_df`. Fold boundaries
   come from `build_validation_folds(df, n_folds=1, horizon_days=15)`, so the
   test uses the real fold logic.
4. Test `test_validation_features_ignore_data_after_cutoff`:
   - build features from the original data;
   - copy the data, replace every `sales` and `transactions` value dated
     after `train_end` (e.g. `x * 10 + 7`, so zeros change too);
   - build features again;
   - on validation rows, compare every feature column except the target
     `sales` with `pandas.testing.assert_frame_equal`.
   The failure message lists which columns changed, so it doubles as a
   map of what R1 must fix.
5. Guard test `test_features_react_to_history_before_cutoff`: change sales
   on a day before `train_end` and assert at least one `sales_lag_*` value
   of a validation row changes. Stops the main test from passing trivially
   (e.g. if all history features became NaN).
6. Mark the main test `@pytest.mark.xfail(strict=True, reason="leakage, fixed by R1")`
   so `uv run pytest -q` stays green and the commit rule holds. `strict=True`
   turns it into a failure as soon as R1 makes it pass, which forces R1 to
   remove the marker.
7. Run `uv run pytest -q`; confirm the main test reports `xfailed` and,
   run once without the marker, fails listing the leaking columns
   (expected: `sales_lag_1/7/14`, `sales_roll_*`, `sales_trend_7_28`,
   `transactions_lag_*`, `transactions_roll_mean_7`).
8. Commit: `test: add leakage regression test for fold features (R2)`.

## Risks And Recovery

- Test passes on current code by accident (e.g. horizon shorter than the
  lags) → step 7 runs it unmarked and checks it really fails; the guard
  test covers the vacuous case.
- Row order differs between the two builds → compare after sorting by
  `date, store_nbr, family` and resetting the index.
- Float noise in rolling std → `assert_frame_equal` with `check_exact=False`
  and a tight `rtol`.
- R1 picks a different entry point → the test only depends on
  `build_fold_features`; R1 can change its body freely. Rollback is
  deleting the new test file and the function.

## Progress

- [x] 1. Create branch
- [x] 2. `build_fold_features` with current behavior
- [x] 3. Synthetic fixture
- [x] 4. Main leakage test
- [x] 5. Guard test
- [x] 6. Strict xfail marker
- [x] 7. Verify red without marker, green with marker
- [x] 8. Commit

## Decisions

- 2026-12-10 (auto): synthetic data instead of real Kaggle CSVs — `data/` is
  gitignored, so a real-data test could not run in CI (R9).
- 2026-12-10 (auto): add a thin `build_fold_features` now — the test must
  fail on the current code by assertion, and R1 needs a cutoff-aware entry
  point anyway.

- 2026-12-10 (user): commit the test with strict `xfail`; R1 removes the marker.
- 2026-12-10 (user): oil stays out of R2; raise oil leakage in R1.

## Needs your input

- [x] 2026-12-10 — How should the failing test be committed? Options:
  (a) strict `xfail` now, R1 removes it; (b) keep the test uncommitted until
  R1 makes it pass. Recommend (a): the commit rule stays satisfied and git
  history shows the test existed before the fix. Blocks: step 6.
- [x] 2026-12-10 — Oil prices after `train_end` are also unknown at forecast
  time, but R1 does not list them as known or unknown. Options: (a) leave
  oil out of R2, raise it in R1; (b) also perturb oil in this test. Recommend
  (a): R2's acceptance check names only sales and transactions. Blocks:
  nothing.

## Validation

- Focused proof: `uv run pytest tests/test_leakage.py -q` — main test
  `xfailed`, guard test passed; unmarked run fails naming the leaking columns.
- End-to-end proof: not applicable until R1.
- Done command: `uv run pytest -q`

## Result

- `uv run pytest -q`: 5 passed, 1 xfailed.
- `uv run pytest -q --runxfail tests/test_leakage.py`: the main test fails
  with 21 leaking columns on the synthetic fold (train_end 2017-02-14):
  `transactions_lag_1/7`, `transactions_roll_mean_7`, `sales_lag_1/7/14`,
  every `sales_roll_*` for windows 7, 14 and 28, and `sales_trend_7_28`.
  `sales_lag_28` is clean (28 > 15-day horizon), as expected.
  `sales_roll_min_28` did not change only because this perturbation raises
  values and the 28-day minimum stays before the cutoff; it still leaks.
- Guard test passes: sales history features do react to data on train_end.
- Follow-up for R1: replace the body of `build_fold_features`, remove the
  `xfail` marker, and decide on oil (`oil_lag_*` uses dates after the cutoff).
