# SPEC: Portfolio-ready demand forecasting (3-day scope)

Status: approved scope, 2026-12-10. Deadline: 2026-12-13.

## Goal

Show a hiring team for a **Data Scientist** role that the author can frame a
forecasting problem, validate it without leakage, improve a model against an
honest baseline, and explain where and why the model fails.

The main audience is an **interviewer who asks follow-up questions**, not a
two-minute README skim. Every number in the repo must survive "how did you
get this, and why should I trust it?".

## Non-goals

- No Kaggle submission or leaderboard score. The competition is used as a
  problem statement only; all scores are offline validation.
- No demo app, API, Docker or deployment.
- No new model families (deep learning, Prophet, ...) unless every
  requirement below is done.

## Known defect that drives this spec

Features are built once on the full training panel and folds are sliced
afterwards (`src/favorita/features/presets.py`, notebook `02_*` cell 5).
Inside a 15-day validation window, `sales_lag_1`, `sales_lag_7`,
`sales_lag_14`, the rolling statistics and `transactions_lag_*` read actual
values from earlier days of the same window. That turns the task into
one-day-ahead forecasting, makes the comparison with the baselines unfair,
and explains why the error "does not grow with horizon". The current best
score (LightGBM F5, RMSLE 0.377) is therefore not a valid 15-day result.

## Requirements

Each requirement lists its acceptance check. Scores always name the
baseline and the validation window (CLAUDE.md).

### R1. Leakage-free 15-day validation

Features for a validation row may use only data dated on or before that
fold's `train_end`. Sales, transactions and their derivatives after the
cutoff are unknown; calendar, holidays, store metadata and `onpromotion`
are known in advance and may be used.

Two designs, to be measured on the same folds; keep the better one:

- **A. Long lags:** keep one global model, use only lags and windows that
  end at least 16 days before the target day.
- **B. Cutoff-anchored (direct):** compute history features per fold from
  data masked after `train_end` ("as of the cutoff"), and add the horizon
  `h = date − cutoff` (1–15) as a feature. Training rows are built the same
  way from several earlier cutoffs.

Accept when: features are built inside the fold loop or are provably
cutoff-safe; the method is documented in the README.

### R2. Leakage regression test

Accept when: a pytest test changes every `sales` and `transactions` value
after a fold's `train_end` and asserts that the features of that fold's
validation rows are unchanged. The test fails on the current code and
passes after R1.

### R3. Honest results table

Re-run on the same 5 folds (15-day horizon, windows 2017-06-02 →
2017-08-15): global mean, naive, seasonal average, Ridge and LightGBM with
the incremental feature sets.

Accept when: the README table holds only post-R1 numbers, with RMSLE per
model, the change versus the best baseline, and error by horizon day
(1–15). The old 0.377 appears only in the "what I fixed" note.

### R4. Measured improvement

"Improved" means better than the **first honest LightGBM score from R3**
(call it v1), on the same folds. Beating the leaked 0.377 is not a goal.

Candidate steps, each kept only if it lowers mean RMSLE versus the previous
step:

1. Design B over design A (R1).
2. Zero-sales handling: predict 0 for series with no sales in the last
   N days before the cutoff.
3. Target and series encodings that are cutoff-safe (store × family mean,
   day-of-week profile).
4. Optuna tuning of LightGBM on folds 1–4, final check on fold 5.

Accept when: an ablation table lists every step with its RMSLE, the delta
versus v1 and versus the best baseline, and the per-fold spread. A step
that does not help stays in the table as "not kept".

### R5. Error analysis

A notebook `04_error_analysis.ipynb` on the final model's validation
predictions.

Accept when it shows, each with one sentence of interpretation:

- error by product family and by store (top and bottom 5);
- error by horizon day;
- error on holidays and paydays versus normal days;
- zero or near-zero series versus high-volume series;
- feature importance (LightGBM gain; SHAP if time allows);
- forecast versus actual for 2–3 representative series.

The notebook ends with 3–5 findings stated in business terms (what a store
planner should trust or distrust in this forecast).

### R6. README for the interview

Accept when the README contains: the problem, the validation design, the
leakage story (found, why it matters, how it was fixed, what it cost),
the honest results and ablation tables, 2–3 plots exported from R5, the
limits, and how to reproduce.

### R7. Code hygiene

Accept when:

- `models/basline.py` is renamed to `baseline.py`; duplicate functional and
  class APIs are reduced to one;
- commented-out code in `pipeline.py` is removed;
- all docstrings and comments are in English;
- notebooks import the installed package (`pip install -e .`) instead of
  editing `sys.path`;
- tests cover fold boundaries (R2 plus at least one fold test);
- `python -m pytest -q` passes.

## Interview readiness

By the deadline the author can answer, from the repo, without notes:

- Why rolling-origin validation with a 15-day horizon, and not a random split?
- What was the leakage, how was it found, and what did fixing it cost?
- Why RMSLE, and why train on `log1p(sales)`?
- What does the model gain over the seasonal baseline, and where does it lose?
- Which features matter, and why external signals (oil, transactions) add
  little?
- What would you do next with one more week?

## Schedule

| Day | Work | Exit check |
|---|---|---|
| 1 (12-11) | R2 test first, then R1 designs A and B, then R3 table | test green; honest v1 known |
| 2 (12-12) | R4 ablation steps, R7 hygiene | ablation table complete |
| 3 (12-13) | R5 notebook, R6 README, interview dry run | README final; all tests pass |

If day 1 overruns, drop R4 steps 3–4 and SHAP first; R1, R2, R3, R5 and R6
are not negotiable.
