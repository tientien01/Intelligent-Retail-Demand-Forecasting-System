# SPEC: Portfolio-ready demand forecasting (3-day scope)

Status: approved scope, 2026-12-10. Deadline: 2026-12-13.

## Goal

Show a hiring team for a **Data Scientist** or **AI Engineer** role that the
author can frame a forecasting problem, validate it without leakage, improve
a model against an honest baseline, explain where and why the model fails,
and serve the model's forecasts through a tested CLI and local API (R9).

The main audience is an **interviewer who asks follow-up questions**, not a
two-minute README skim. Every number in the repo must survive "how did you
get this, and why should I trust it?".

## Non-goals

- No Kaggle submission or leaderboard score. The competition is used as a
  problem statement only; all scores are offline validation.
- No production hardening: no authentication, no drift monitoring, no
  scheduled retraining, no Azure ML workspace or managed endpoints. R9 is a
  thin serving layer, and the README says so.
- No new model families (deep learning, Prophet, ...) unless every
  requirement below is done.

## Known defect that drives this spec

Features are built once on the full training panel and folds are sliced
afterwards (`src/favorita/features/presets.py`, notebook `02_*` cell 5).
Inside a multi-day validation window, `sales_lag_1`, `sales_lag_7`,
`sales_lag_14`, the rolling statistics and `transactions_lag_*` read actual
values from earlier days of the same window. That turns the task into
one-day-ahead forecasting, makes the comparison with the baselines unfair,
and explains why the error "does not grow with horizon". The current best
score (LightGBM F5, RMSLE 0.377) is therefore not a valid multi-day result.

## Requirements

Each requirement lists its acceptance check. Scores always name the
baseline and the validation window (CLAUDE.md).

### R1. Leakage-free 16-day validation

The horizon is 16 days, the full Kaggle test window (2017-08-16 → 2017-08-31).
It was 15 until 2026-12-11, which left 2017-08-31 unforecast; every
number was re-run at 16 days.

Features for a validation row may use only data dated on or before that
fold's `train_end`. Sales, transactions and their derivatives after the
cutoff are unknown; calendar, holidays, store metadata and `onpromotion`
are known in advance and may be used.

Two designs, to be measured on the same folds; keep the better one:

- **A. Long lags:** keep one global model, use only lags and windows that
  end at least 16 days before the target day.
- **B. Cutoff-anchored (direct):** compute history features per fold from
  data masked after `train_end` ("as of the cutoff"), and add the horizon
  `h = date − cutoff` (1–16) as a feature. Training rows are built the same
  way from 52 weekly earlier cutoffs; the last is `train_end − 16`,
  so every training target is on or before `train_end`.

Accept when: features are built inside the fold loop or are provably
cutoff-safe; the method is documented in the README.

### R2. Leakage regression test

Accept when: a pytest test changes every `sales` and `transactions` value
after a fold's `train_end` and asserts that the features of that fold's
validation rows are unchanged. The test fails on the current code and
passes after R1.

### R3. Honest results table

Re-run on the same 5 folds (16-day horizon, windows 2017-05-28 →
2017-08-15, 28,512 rows per fold): global mean, naive, seasonal average, Ridge and LightGBM with
the incremental feature sets.

Fairness and reproducibility fixes that come first:

- **Lag baselines:** the lag baseline (`models/baseline.py`, then named
  `basline.py`) falls back to the
  global mean on forecast days beyond `lag_days` (days 8–16 for `lag_7`,
  days 15–16 for `lag_14`). Use the latest same-weekday value on or before the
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
  CatBoost only if time allows), Ridge, LightGBM tuning (only if R4 step 4
  is done), and one "comparison
  and final model" section that merges the current sections 09 and 11.
  The ensemble section stays only as R4 step 5. The empty sections
  06 Sequence / Deep Learning, 07 Advanced Forecasting Models and
  12 Model Registry are removed; their ideas move to the README
  "Next steps" (R6).

Accept when: the README table holds only post-R1 numbers, with RMSLE per
model, the change versus the best baseline, the per-fold spread, and error
by horizon day (1–16). The old 0.377 appears only in the "what I fixed"
note. Notebook 03 runs top to bottom on a fresh kernel.

### R4. Measured improvement

"Improved" means better than the **first honest LightGBM score from R3**
(call it v1), on the same folds. Beating the leaked 0.377 is not a goal.

Candidate steps, each kept only if it lowers the mean RMSLE over the
selection folds (folds 1–4) by more than 0.002 versus the previous kept step.
Fold 5 is the holdout: its RMSLE is reported next to every step but never
decides keep or drop (decided 2026-12-11). Every free choice (zero-sales
window, Optuna parameters, Ridge alpha, ensemble weight) is also made on
folds 1–4 only. Steps 1–2 are required; steps 3–5 are stretch goals, done
only if R9 is on schedule:

1. Design B over design A (R1).
2. Zero-sales handling: predict 0 for series with no sales in the last
   N days before the cutoff.
3. Target and series encodings that are cutoff-safe (store × family mean,
   day-of-week profile).
4. Optuna tuning of LightGBM on folds 1–4, fold 5 reported only. First fix
   `tuning/optuna_runner.py`: it passes the string columns `model_name` and
   `model_family` to `log_metrics`, which casts every value to float and
   crashes on trial 0.
5. Average of the Ridge and LightGBM predictions in `log1p` space (aligned
   on fold, date, store and family), with the Ridge alpha and the blend
   weight chosen on folds 1–4, kept only if it beats the best single model.

When R10 kept any feature step, its final model enters the chain right after
v1 ("1b. R10 final", `r4_ablation --r10-dir`), and every later retrain uses
the R10 feature options.

Accept when: an ablation table lists every step with its RMSLE (all folds,
selection-fold mean and holdout fold), the delta versus v1 and versus the
best baseline, and the per-fold spread; `fold_deltas.csv` holds the paired
per-fold deltas versus the previous kept step. A step that does not help
stays in the table as "not kept".

Result (2026-12-11, `artifacts/r4/ablation.csv`): no step was kept, so the
final model is v1 (folds 1–4 0.3874, fold 5 0.4079, baseline
`log_weekday_profile` 0.4154 / 0.5244). The closest step, Optuna, was
−0.0015 on folds 1–4, inside the tie band.

### R10. EDA-driven feature experiments

Findings of the reworked EDA (notebook 01) turned into switches of
`favorita.features.options.FeatureOptions`, each tested on top of the
options kept so far, from v1 (R3 `lightgbm_G5`, reused), with the R3
LightGBM settings. Same keep rule as R4: selection folds 1–4, tie band
0.002, fold 5 reported only. All switches off reproduce the R3 frames
exactly.

1. `filter_leading_zeros`: drop training rows of a series that has not sold
   yet at the row's cutoff.
2. `filter_closures`: drop training rows whose store sold 0 in total on the
   target date while another store sold.
3. `filter_dead_series`: drop training rows of a series with no sale in the
   28 days up to the cutoff.
4. `pay_cycle`: days since and to the nearest payday (15th, month end).
5. `rel_promo`: target-date `onpromotion` divided by the series' mean over
   the 28 and 56 days up to the cutoff.
6. `clean_outliers`: cap the store 39 MEATS 2016-10-07 spike at the max of
   the previous 56 days (only when dated on or before `train_end`).
7. `quake`: the April 2016 earthquake lies in the 56 days up to the cutoff.

Filters change the training frame only; the validation frame is never
filtered, so every step is scored on the same rows as v1. A separate Ridge
comparison tests one-hot `dayofweek` and `day` (`ridge_G5_onehot` versus
`ridge_G5`).

Run with `uv run python -m favorita.experiments.r10_feature_experiments
--r3-dir artifacts/r3 --out artifacts/r10`.

Accept when: `ablation.csv`, `fold_metrics.csv`, `fold_deltas.csv`,
`predictions.parquet`, `rmsle_by_horizon.csv` and `final_config.json` (the
kept options) are written; each option has a leak test (data after the
cutoff never changes training rows or features); `uv run pytest -q` passes.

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
limits, how to reproduce, the R9 serving architecture (one diagram or
list: train → artifact → batch predict → API), how to start the API
locally, and a short "Next steps" section: cloud deployment
(Docker image and a managed container service), sequence and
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

Status: done 2026-12-10 (plan `docs/plans/completed/r7-code-hygiene.md`).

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
- tests cover fold boundaries (R2 plus at least one fold test);
- repository layout is unambiguous:
  - notebooks are numbered so the run order is clear, and the README
    states which one is the data dictionary (now `00_data_dictionary`;
    the leaky 02a/02b feature notebooks were later replaced by
    `02_feature_experiments`, see R10);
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
- `uv run pytest -q` passes.

### R9. Serving layer (local)

Status: done 2026-12-10 locally; CI to be confirmed on GitHub
(plan `docs/plans/completed/r9-serving-layer.md`).

A thin, honest path from the trained model to a local endpoint. It starts
only after R1–R3, so it never packages a leaky model. Docker and cloud
deployment are out of scope (decided 2026-12-10): the forecast is a batch
file computed from a static 2017 dataset, so a public endpoint would serve
a fixed file to no users. They move to the README's "Next steps".

- **CLI** (`src/favorita/cli.py`, exposed as `favorita` via
  `[project.scripts]`):
  - `uv run favorita train` fits the final model on all data up to the
    last training date with the `src/` feature pipeline, and saves the
    model plus metadata (feature list, cutoff, package version, validation
    RMSLE and its baseline) to `artifacts/models/`;
  - `uv run favorita predict --cutoff 2017-08-15` builds cutoff-safe
    features with the same code and writes the 16-day forecast for every
    store × family to `artifacts/forecasts/`.
- **Batch, not on-the-fly, inference:** the API serves the forecast file
  produced by `predict`. It then needs neither `train.csv` nor the feature
  pipeline at request time, and train and serve share one code path. This
  choice and its limit (forecasts are refreshed by re-running `predict`,
  not per request) are documented in the README.
- **API** (`src/favorita/api.py`, FastAPI + uvicorn), started locally with
  `uv run uvicorn favorita.api:app`:
  - `GET /health`;
  - `GET /metadata`: model version, cutoff, validation RMSLE and baseline;
  - `GET /forecast?store_nbr=1&family=DAIRY`: 16 dated forecasts; unknown
    store or family returns 404, invalid input returns 422.
- **Tests:** `tests/test_api.py` uses FastAPI's `TestClient` with a tiny
  fixture forecast file, no real data; a train/serve parity test asserts
  that `predict` builds the same feature columns as training.
- **CI** (`.github/workflows/ci.yml`): on every push and pull request,
  `uv sync` and `uv run pytest -q`.
- **Approvals:** pushing to GitHub waits for the author's explicit go.

New dependencies: `fastapi` and `uvicorn` (runtime), `httpx` (dev, for
`TestClient`); `uv.lock` and `requirements.txt` are regenerated.

Accept when: `train` and `predict` run end to end from the raw CSVs; API
and parity tests pass locally and in CI; `uv run uvicorn favorita.api:app`
serves `/forecast` locally.

## Interview readiness

By the deadline the author can answer, from the repo, without notes:

- Why rolling-origin validation with a 16-day horizon, and not a random split?
- What was the leakage, how was it found, and what did fixing it cost?
- Why RMSLE, and why train on `log1p(sales)`?
- What does the model gain over the seasonal baseline, and where does it lose?
- Which features matter, and why external signals (oil, transactions) add
  little?
- How is the model served, why batch forecasts instead of on-the-fly
  features, and how do train and serve stay consistent?
- What is missing before real production use (deployment, auth,
  monitoring, retraining), and why was it left out?
- What would you do next with one more week?

## Schedule

| Day | Work | Exit check |
|---|---|---|
| 1 (12-11) | R2 test first, then R1 designs A and B with R8 features, baseline fixes, then R3 table | tests green; honest v1 known |
| 2 (12-12) | R4 steps 1–2, notebook 03 re-run, R7 hygiene, R9 CLI (`train`, `predict`) | ablation table complete; forecast file produced |
| 3 (12-13) | R9 API and CI; R5 notebook, R6 README, interview dry run | README final; CI green; API serves locally |

If the schedule slips, drop in this order: SHAP, R4 steps 3–5, the R5
holiday and payday breakdown. R1–R3, R6, R8, the rest of R5, and R9 (CLI,
API, CI) are not negotiable.

## Review log

2026-12-10: read-only ML and Python reviews of `src/` and notebooks 02–03
added the R3 fairness fixes, the Optuna fix in R4, R8, and the R7
packaging and dead-code items. Fold boundaries, the RMSLE formula and
per-fold Ridge preprocessing were found correct.

2026-12-10: notebook 03 scope reduced (no sequence, advanced or registry
sections); all notebooks, comments and docstrings translated to English.

2026-12-10: environment moved to uv. Target roles widened to AI Engineer:
R9 added (CLI, batch-served FastAPI, Docker, CI, Azure Container Apps on
Azure for Students); R4 steps 3–5 became stretch goals to fit three days.

2026-12-10: R7 done. A read-only review of the branch found one hole in the
LightGBM subsample guard (aliases resolved in the wrong order), fixed with a
regression test. It also noted that `PROJECT_ROOT` from the package location
breaks in a non-editable install; R9's Docker step must keep the install
editable or add a path override.

2026-12-10: R9 scope cut to the CLI, a local API and CI. Docker and the
Azure deployment are dropped: batch forecasts of a static dataset give a
public endpoint no user. Both move to the README's "Next steps". The
non-editable-install note on `PROJECT_ROOT` above no longer applies.

2026-12-10: R5 done (notebook 04, figures in `docs/figures/`). R6: the
author removed the CI badge from the README and from R6's acceptance check;
CI itself still runs on every push and pull request.

2026-12-11: horizon raised from 15 to 16 days (the full Kaggle test
window) and every result re-run. The R4 keep rule lost its fold-5 veto:
folds 1–4 decide every step and choice, fold 5 is reported only. R10
added (no step kept); R4 kept no step, so v1 is the final and served
model. Weekday-aligned training cutoffs were measured and rejected.
