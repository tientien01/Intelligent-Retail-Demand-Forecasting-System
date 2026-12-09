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

Fairness and reproducibility fixes that come first:

- **Lag baselines:** `predict_lag` (`models/basline.py`) falls back to the
  global mean on forecast days beyond `lag_days` (days 8–15 for `lag_7`,
  day 15 for `lag_14`). Use the latest same-weekday value on or before the
  cutoff instead. Every baseline (global mean, naive, lag_7/14/28,
  seasonal average, store × family mean) is printed in the table, so the
  "best baseline" choice can be audited.
- **Same target transform:** every model family trains on `log1p(sales)`
  and predicts with `expm1`; `log_target` defaults to True in all adapters.
  If time is short, drop XGBoost and CatBoost from the table rather than
  report them unfairly.
- **Notebook 03 runs:** its `model_family` values match the registry
  (`lightgbm`, `ridge`, ...), and it rebuilds features from `src/` instead
  of reading `train_features_F5.parquet`, whose provenance is unknown.
- **One source per number:** the README states which notebook produced
  each row.
- **Notebook 03 scope:** keep configuration, data contract, feature audit,
  validation contract, baselines, tree-based models (LightGBM; XGBoost and
  CatBoost only if time allows), Ridge, LightGBM tuning, and one "comparison
  and final model" section that merges the current sections 09 and 11.
  The ensemble section stays only as R4 step 5. The empty sections
  06 Sequence / Deep Learning, 07 Advanced Forecasting Models and
  12 Model Registry are removed; their ideas move to the README
  "Next steps" (R6).

Accept when: the README table holds only post-R1 numbers, with RMSLE per
model, the change versus the best baseline, the per-fold spread, and error
by horizon day (1–15). The old 0.377 appears only in the "what I fixed"
note. Notebook 03 runs top to bottom on a fresh kernel.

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
4. Optuna tuning of LightGBM on folds 1–4, final check on fold 5. First fix
   `tuning/optuna_runner.py`: it passes the string columns `model_name` and
   `model_family` to `log_metrics`, which casts every value to float and
   crashes on trial 0.
5. Simple average of the Ridge and LightGBM predictions (aligned on fold,
   date, store and family), kept only if it beats the best single model.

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
limits, how to reproduce, and a short "Next steps" section: sequence and
deep learning models (N-BEATS, N-HiTS, TFT), a two-stage zero / non-zero
model for intermittent families, and per-family models, each with one line
on why it was left out of this scope.

### R8. Domain-correct features

Done together with R1, since the history features are rewritten there.

- **Payday:** `is_payday` is true on the 15th and on the last day of every
  month (`calendar.py` currently uses days 15 and 31 only).
- **Holidays:** drop rows with `transferred == True` (the day was not
  celebrated), keep `Transfer`, `Bridge` and `Additional` rows, treat
  `Event` separately from holidays, and apply regional and local holidays
  only to stores in that state or city.
- **Calendar-based lags:** lags and rolling windows count calendar days, not
  rows. Reindex each series to a full daily grid (train.csv has no Dec 25;
  transactions.csv skips closed days) before `shift` and `rolling`.
- **Oil:** reindex oil prices to a daily calendar and forward-fill before
  merging, so weekends are not NaN.
- **Notebook-only features:** `add_low_demand_features` (notebook 02,
  linear) moves into `src/` and follows the R1 cutoff rule.

Accept when: each item has a unit test on a toy frame (payday in 30-day
months and February, a transferred holiday, a series with a missing date,
an oil weekend), and the R3 table is produced with these features.

### R7. Code hygiene

Accept when:

- `config.PROJECT_ROOT` is derived from the package location, not the
  working directory, so scripts and tests run from the repo root;
- `pyproject.toml` has `[build-system]` and `[project]` tables, the
  environment is managed with uv (`uv sync`, `uv.lock`), and every import
  uses `favorita...` (not `src.favorita...`) (done 2026-12-10; the notebooks'
  leftover `sys.path` blocks are removed when they are re-run);
- dead modules are removed: `features/builder.py`,
  `features/feature_engineering.py`, `models/trainers.py`, and
  `validation/contracts.build_fold_indices`;
- LightGBM parameters are reproducible: a fixed `n_jobs` and seed, and
  `subsample` used only together with `subsample_freq`;
- `models/basline.py` is renamed to `baseline.py`; duplicate functional and
  class APIs are reduced to one;
- commented-out code in `pipeline.py` is removed;
- all docstrings, comments and notebook text are in English (done
  2026-12-10; notebook outputs are refreshed when the notebooks are re-run);
- notebooks import the installed package (`pip install -e .`) instead of
  editing `sys.path`;
- tests cover fold boundaries (R2 plus at least one fold test);
- repository layout is unambiguous:
  - notebooks are renamed so the run order is clear
    (`02a_features_ridge.ipynb`, `02b_features_lightgbm.ipynb`), and the
    README states that `00_understanding_data` is the data dictionary;
  - `features/preprocess.py` (Ridge-only preprocessing) moves into
    `models/linear.py`;
  - `validation/contracts.py` is renamed to `validation/folds.py`, so it no
    longer shares a name with `models/contracts.py`;
  - generated feature files live in `data/processed/`, not in `data/`;
  - `artifacts/models/ridge_with_rolling_final.joblib` (selected on leaked
    scores) is removed from git and `artifacts/models/` is gitignored;
  - the empty `app/` folder is deleted;
  - `.tientien/state/` is gitignored and untracked;
- dependencies list only what is imported: `torch`, `python-dotenv` and
  `PyYAML` are removed and `jupyter` is a dev dependency (done 2026-12-10);
  `xgboost` and `catboost` go too if their rows are dropped from R3;
  `requirements.txt` is regenerated with `uv export` after every change;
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
| 1 (12-11) | R2 test first, then R1 designs A and B with R8 features, baseline fixes, then R3 table | tests green; honest v1 known |
| 2 (12-12) | R4 ablation steps, notebook 03 re-run, R7 hygiene | ablation table complete |
| 3 (12-13) | R5 notebook, R6 README, interview dry run | README final; all tests pass |

If day 1 overruns, drop in this order: SHAP, R4 steps 3–4, XGBoost and
CatBoost rows, the minor R7 items. R1, R2, R3, R5, R6 and R8 are not
negotiable.

## Review log

2026-12-10: read-only ML and Python reviews of `src/` and notebooks 02–03
added the R3 fairness fixes, the Optuna fix in R4, R8, and the R7
packaging and dead-code items. Fold boundaries, the RMSLE formula and
per-fold Ridge preprocessing were found correct.

2026-12-10: notebook 03 scope reduced (no sequence, advanced or registry
sections); all notebooks, comments and docstrings translated to English.
