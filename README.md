# Intelligent Retail Demand Forecasting System

Daily sales forecasting for **Corporación Favorita**, a grocery chain in Ecuador, built on the Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

**Task:** predict `sales` for every (store × product family) pair (54 stores × 33 families = 1,782 series) for the
16 days after the training data ends, 2017-08-16 → 2017-08-31 (the full Kaggle test window). **Metric:** RMSLE.

**In short:** the final model (v1, LightGBM) scores RMSLE **0.3874** against **0.4154** for the best simple
baseline on the four folds that made every modelling choice, and **0.4079** against **0.5244** on a
16-day holdout fold that took no R4/R10 decision (5 rolling folds × 16 days, 2017-05-28 → 2017-08-15). An earlier score of 0.377 came from a
leakage bug, which was found and fixed ([the leakage bug](#the-leakage-bug-found-why-it-mattered-fixed-what-it-cost)).
The model is reliable for staple families and large stores, and weak on low-volume lines and level shifts such
as back-to-school ([Where the model fails](#where-the-model-fails-r5)). A CLI and a local API serve its 16-day
forecast ([Serving the forecast](#serving-the-forecast)).

## Results

Validation: 5 rolling-origin folds × 16 days, 2017-05-28 → 2017-08-15, 28,512 rows per fold (1,782 series ×
16 days), every model scored on the same rows. **Folds 1–4** (2017-05-28 → 07-30) made every keep/drop decision
and every tuned choice; **fold 5** (2017-07-31 → 08-15) is the holdout, reported but never used to decide. The
baseline is `log_weekday_profile`, the best of 8 baselines. Sources: `artifacts/r3/summary.csv` and
`fold_metrics.csv`, printed in notebook 03 (section 11).

| Window | Baseline (log weekday profile) | **v1 LightGBM** | Change |
|---|---:|---:|---:|
| Folds 1–4 mean (selection) | 0.4154 | **0.3874** | −0.0280 (−6.7%) |
| Fold 5 (holdout) | 0.5244 | **0.4079** | −0.1165 (−22.2%) |
| 5-fold mean | 0.4372 (std 0.0492) | **0.3915** (std 0.0109) | −0.0457 (−10.5%) |

Read the folds 1–4 gap as the typical gain. The holdout gap is large because the baseline breaks down in that
window (a national holiday and the back-to-school ramp); the 5-fold percentage is pulled up by that one window.

### Model comparison (R3)

From `favorita.experiments.r3_results` (`artifacts/r3/`). "vs. baseline" is the 5-fold mean against the log
weekday profile.

| Model | Features | 5-fold RMSLE | Std | Folds 1–4 | Fold 5 | vs. baseline |
|---|---|---:|---:|---:|---:|---:|
| Global mean | – | 3.3940 | 0.0108 | 3.3967 | 3.3834 | +676% |
| Store × family mean | – | 0.6879 | 0.0183 | 0.6863 | 0.6945 | +57.3% |
| Naive (last value before the cutoff) | – | 0.6114 | 0.0299 | 0.5994 | 0.6595 | +39.8% |
| Lag 7 / 14 / 28 (latest same-phase value) | – | 0.5418 / 0.5515 / 0.5691 | ≈ 0.04 | 0.5230 / 0.5331 / 0.5546 | 0.617–0.627 | +23.9% to +30.2% |
| Seasonal average (last 4 same weekdays) | – | 0.4676 | 0.0441 | 0.4517 | 0.5311 | +6.9% |
| **Log weekday profile** (14-day log level + 56-day log weekday profile) | – | **0.4372** | 0.0492 | **0.4154** | 0.5244 | – |
| Ridge | G1 calendar | 0.7665 | 0.0227 | 0.7571 | 0.8039 | +75.3% |
| Ridge | G2 + sales history | 0.4533 | 0.0316 | 0.4393 | 0.5092 | +3.7% |
| Ridge | G3 + weekday profile, intermittency | 0.4394 | 0.0359 | 0.4235 | 0.5031 | +0.5% |
| Ridge | G4 + external (holidays, oil, transactions, store) | 0.4387 | 0.0361 | 0.4228 | 0.5022 | +0.3% |
| Ridge | G5 + promotions | 0.4370 | 0.0354 | 0.4215 | 0.4990 | −0.05% |
| LightGBM | G1 calendar | 0.5124 | 0.0729 | 0.4995 | 0.5640 | +17.2% |
| LightGBM | G2 + sales history | 0.4125 | 0.0323 | 0.3986 | 0.4680 | −5.7% |
| LightGBM | G3 + weekday profile, intermittency | 0.4110 | 0.0344 | 0.3963 | 0.4701 | −6.0% |
| LightGBM | G4 + external (holidays, oil, transactions, store) | 0.4135 | 0.0365 | 0.3975 | 0.4774 | −5.4% |
| **LightGBM (v1)** | **G5 + promotions** | **0.3915** | **0.0109** | **0.3874** | **0.4079** | **−10.5%** |
| LightGBM, design A | long lags (≥ 16 days), all features | 0.4035 | 0.0191 | 0.4021 | 0.4094 | −7.7% |

Error by forecast day (RMSLE, 5 folds pooled, `artifacts/r3/rmsle_by_horizon.csv`):

| Day | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Log weekday profile | 0.405 | 0.429 | 0.428 | 0.440 | 0.437 | 0.440 | 0.464 | 0.443 | 0.460 |
| LightGBM v1 | 0.371 | 0.381 | 0.384 | 0.389 | 0.390 | 0.392 | 0.404 | 0.397 | 0.407 |

Findings (paired per-fold deltas in notebook 03, section 5):

- **A log-scale baseline is hard to beat.** The log weekday profile (0.4372) is 0.030 better than the plain
  seasonal average (0.4676), because RMSLE scores log errors. It was added after a review showed the arithmetic
  baseline flattered the model.
- **v1 beats it on every fold**: by 0.026–0.031 on folds 1–4 and by 0.1165 on fold 5. Ridge G5 only ties the
  baseline overall (−0.0002) and is worse on folds 1–4: the gain needs interactions between promotions, stores
  and families that a linear model does not get.
- **Sales history (G2) carries most of the gain** (−0.0999 vs calendar-only G1, every fold). G3 and G4 are
  within noise; G4 even hurts three of five folds and stays only because the groups are cumulative.
- **Promotions (G5) help every fold** (−0.0047 to −0.0148 on folds 1–4), but most of their average gain comes from
  fold 5 (−0.0695).
- **Design B beats design A on every fold**, unevenly (−0.0392 on fold 4, −0.0015 to −0.0085 elsewhere), and is
  steadier across folds (std 0.0109 vs 0.0191).
- **Error grows with the horizon**, from 0.371 on day 1 to 0.407 on day 16, as an honest 16-day forecast should.

### Tried, not kept (R10 and R4)

Each step was added on top of v1 and kept only if it lowered the **folds 1–4 mean by more than 0.002** (the tie
band, set after the review of the earlier 15-day run and fixed before the 16-day runs); fold 5 is reported only. **No step was kept**, so the final model is v1. Sources:
`artifacts/r10/ablation.csv` (notebook 02) and `artifacts/r4/ablation.csv` + `fold_deltas.csv` (notebook 03).
Baseline for the whole table: v1 at 0.3874 on folds 1–4 and 0.4079 on fold 5. `artifacts/` is not committed
(it is regenerated by the runners below); on GitHub every number can be checked in the notebook outputs.

| Stage | Step | Folds 1–4 Δ vs v1 | Folds 1–4 better | Fold 5 RMSLE |
|---|---|---:|:---:|---:|
| R10 | Drop training rows before a series' first sale | +0.0013 | 1/4 | 0.4101 |
| R10 | Drop training rows of closed store-days | +0.0003 | 2/4 | 0.4042 |
| R10 | Drop training rows of dead series (no sale in 28 days) | +0.0029 | 0/4 | 0.4064 |
| R10 | Pay-cycle features (days since / to payday) | +0.0004 | 1/4 | 0.4071 |
| R10 | Promotion relative to the series' usual level | −0.0009 | 4/4 | 0.4051 |
| R10 | Cap the store 39 MEATS outlier | +0.0007 | 1/4 | 0.4096 |
| R10 | April 2016 earthquake flag | +0.0012 | 0/4 | 0.4079 |
| R4 | Zero-sales rule (predict 0 after 28 zero days) | −0.0002 | 4/4 | 0.4130 |
| R4 | G6 encodings (last-year sales, family and store means) | +0.0030 | 0/4 | 0.4025 |
| R4 | Optuna-tuned LightGBM (23 trials, 1000 trees) | −0.0015 | 4/4 | 0.4047 |
| R4 | Ridge + LightGBM average in log space (weight 0.9) | −0.0001 | 1/4 | 0.4123 |

**Why Optuna was not adopted:** it improved all four selection folds but only by 0.0015 on average, inside the
band fixed before the run; its better fold-5 score (0.4047 vs 0.4079) cannot be used, because adopting a step
after seeing the holdout would turn fold 5 into a selection fold.

Also measured and rejected: training cutoffs aligned to the forecast cutoff's weekday (folds 1–4 0.3893 vs
0.3874, fold 5 0.4170 vs 0.4079; recorded in `docs/plans/active/notebook-overhaul.md`). A Ridge one-hot
weekday / day-of-month variant was +0.0012 worse than Ridge G5 on folds 1–4.

### How the validation works

- Fold *k* has a `train_end` and forecasts the 16 days after it. Sales, transactions and oil prices dated after
  `train_end` are hidden before any feature is built. Calendar, holidays, store metadata and promotions are known
  in advance and stay visible.
- **Design B** builds features "as of a cutoff" and adds the horizon `h` (1–16). Training rows come from 52
  weekly cutoffs; the last is `train_end − 16`, so every training target is on or before `train_end`.
  **Design A** builds one panel in which every history feature ends at least 16 days before the target day.
- LightGBM (500 trees, learning rate 0.05, 31 leaves, seed 42, deterministic) and Ridge (alpha 1.0) train on
  `log1p(sales)`. Baselines use all history up to the cutoff.
- `tests/test_leakage.py` changes every sales, transaction and oil value after the cutoff and asserts that no
  validation feature changes, for both designs.

### The leakage bug: found, why it mattered, fixed, what it cost

- **Found.** An earlier version of this README reported RMSLE **0.377** for LightGBM. A review of the feature
  code found the bug; the symptom that confirms it is the error by forecast day, which did not grow with the
  horizon, something a real multi-day forecast cannot do.
- **Why it mattered.** Features were built once on the full panel and the folds were sliced afterwards. Inside
  a validation window, `sales_lag_1`, the rolling statistics and the transaction lags read actual sales from
  earlier days of the same window. The score measured one-day-ahead accuracy, which is not the task, and the
  comparison with the baselines (which only see data up to the cutoff) was unfair.
- **Fixed.** Each fold now hides sales, transactions and oil after its cutoff *before* any feature is built,
  and features are computed "as of the cutoff" (design B). `tests/test_leakage.py` fails if any validation
  feature moves when the future changes. The leaky feature notebooks were replaced by notebook 02.
- **What it cost.** The honest v1 score is 0.3915 (5-fold mean) instead of 0.377, and its lead over the best
  baseline is 6.7% on folds 1–4. The same review showed that the arithmetic seasonal baseline flattered the
  model, so the log weekday profile baseline was added.

## Where the model fails (R5)

`notebooks/04_error_analysis.ipynb` splits v1's validation error (5 folds × 16 days, 2017-05-28 → 2017-08-15,
against the log weekday profile baseline). Breakdowns are pooled over the rows of each group; groupings that
depend on sales use only data up to each fold's cutoff.

![Error by series volume](docs/figures/r5_error_by_volume.png)

**Volume explains the error better than any other split.** Series that sell 1–10 units a day are 21.8% of rows
but 49.6% of the squared log error (RMSLE 0.591), and are under-forecast by 30.4% in total. Series selling 100
or more a day are 38.5% of rows and 10.6% of the error. The model beats the baseline in every volume bucket.

![Forecast versus actual for three series](docs/figures/r5_forecast_vs_actual.png)

**Three typical series.** The largest series (store 45, GROCERY I) follows the weekly cycle with RMSLE 0.127.
A low-volume series (store 26, CELEBRATION, about 6 a day) gets a smooth level and misses the day-to-day spikes
(RMSLE 0.571). Store 45 SCHOOL AND OFFICE SUPPLIES shows the systematic failure: before the back-to-school ramp
the forecast is 5% of actual (fold 4), and ten days into it still only 26% (fold 5).

![Error by forecast day](docs/figures/r5_error_by_horizon.png)

**Error grows with the horizon**, from 0.376 on days 1–2 to 0.402 on days 12–16, and the lead over the
baseline stays between 0.033 and 0.060 on every day. The baseline's worst day (day 12) is 2017-08-11, a
national holiday in fold 5.

What a store planner should take from this:

1. **Trust it for staples and large stores.** GROCERY I, PRODUCE, DAIRY and BREAD/BAKERY (54% of units sold)
   have RMSLE 0.136–0.158 and a total volume error within −1.9% to +2.8%.
2. **Read low-volume lines as a range, not a number.** They carry half of the error and are under-forecast;
   order them with safety stock.
3. **Expect it to lag level shifts, even ones that have started.** Back-to-school and a July GROCERY II surge
   make 8 of the 10 worst series. Seasonal campaigns need a planner override.
4. **Holidays are harder (0.432 vs 0.391 on normal days) but far better than the baseline (0.552).** Most
   holiday rows come from one date, so read that result with care.
5. **Size of the error in units:** off by 12.9% of units sold (WAPE) against 15.5% for the baseline, with no
   prediction interval.

The model mostly forecasts "the recent level, shaped by the weekday": `sales_mean_7` alone holds 75.5% of
LightGBM's gain and the six sales-history features 97.2%. That explains both its accuracy on stable staples and
its lag on level shifts.

## Notebooks

Run in order; each one reads the artifacts of the runners below and prints every number its text quotes.

| Notebook | Question it answers | Headline result |
|---|---|---|
| [00_data_dictionary](notebooks/00_data_dictionary.ipynb) | What does each file and column mean? | The test set is the 16 days 2017-08-16 → 08-31; promotions are known in advance. |
| [01_data_exploration_and_EDA](notebooks/01_data_exploration_and_EDA.ipynb) | What in the data should shape the model and the validation? | 18 findings mapped to decisions, e.g. train on `log1p(sales)`; 59% of zeros are leading zeros or dead series. |
| [02_feature_experiments](notebooks/02_feature_experiments.ipynb) | Do the EDA feature ideas help a leak-free LightGBM? (R10) | No: 0 of 7 steps cleared the 0.002 band on folds 1–4; the best, relative promotion, gained 0.0009. |
| [03_model_selection](notebooks/03_model_selection.ipynb) | Which model, and how much better than a baseline? (R3, R4) | v1 LightGBM G5: 0.3874 vs 0.4154 on folds 1–4, 0.4079 vs 0.5244 on the holdout; no R4 step kept. |
| [04_error_analysis](notebooks/04_error_analysis.ipynb) | Where and why does the final model fail? (R5) | Series selling 1–10 a day cause 49.6% of the squared log error; the model lags level shifts. |

## Glossary

| Term | Meaning |
|---|---|
| **Baseline** | A rule with no learned parameters. "The baseline" is the best one, `log_weekday_profile`. (The folders `artifacts/*_h15_baseline` use the word differently: snapshots of the earlier 15-day run, kept for comparison.) |
| **Design A / B** | A: one daily panel with lags of at least 16 days. B ("direct"): one row per series, training cutoff and horizon `h`, history features computed as of the cutoff. B is used by every final model. |
| **G1–G5** | Cumulative feature groups: G1 calendar, store, family, `h`; G2 + recent sales levels; G3 + weekday profile and zero rates; G4 + holidays, oil, transactions, store metadata; G5 + promotions (48 features). |
| **G6** | G5 + last-year sales and family / store means as of the cutoff. Tried in R4, not kept. |
| **v1** | LightGBM on design B with G5 and fixed parameters (500 trees). The first honest LightGBM, and the final, served model. |
| **Folds 1–4 / holdout** | Folds 1–4 make every decision; fold 5, the most recent, is the holdout and is only reported. |
| **Tie band** | A step is kept only if it lowers the folds 1–4 mean RMSLE by more than 0.002. |
| **R1, R3, R4, R5, R9, R10** | Requirement ids in [SPEC.md](SPEC.md): leak-free validation, results table, improvement chain, error analysis, serving, EDA feature experiments. |

## Repository layout

```
notebooks/      00-04, see the table above
src/favorita/
  data/         loading and schema checks
  features/     calendar, history (as of the cutoff), external, presets, R10 options
  models/       baselines, linear and tree-based models, factory
  validation/   rolling-origin folds
  evaluation/   RMSLE, MAE, RMSE, bias; error analysis by group
  experiments/  R3 / R10 / R4 runners that produce every reported number
  tracking/     MLflow integration
  tuning/       Optuna runner
  serving.py    train the final model, forecast the next 16 days
  cli.py        `favorita train` / `favorita predict`
  api.py        local FastAPI app serving the forecast file
tests/          pytest suite (leakage, features, runners, serving, API)
docs/           plans, figures used in this README
```

## Getting started

```bash
uv sync                 # creates .venv from uv.lock (pip users: pip install -r requirements.txt && pip install -e .)
# download the competition CSVs into data/raw/
uv run pytest -q
```

Reproduce every reported number, in order (times from one 8-thread laptop run):

```bash
uv run python -m favorita.experiments.r3_results               # ~27 min (measured): baselines, Ridge, LightGBM -> artifacts/r3/
uv run python -m favorita.experiments.r10_feature_experiments  # ~35 min (measured): EDA feature steps -> artifacts/r10/
uv run python -m favorita.experiments.r4_ablation --r10-dir artifacts/r10 --timeout 3600  # ~81 min (measured), mostly Optuna -> artifacts/r4/
uv run favorita train                                          # ~1 min: final model -> artifacts/models/ (needed by notebook 04)
```

Then start Jupyter with `uv run jupyter lab` (or pick the `.venv` kernel in VS Code) and run notebooks 02–04.
Notebooks 00–01 read only the raw CSVs.

## Serving the forecast

```bash
uv run favorita train                          # ~1 min: final model on all data up to 2017-08-15
uv run favorita predict --cutoff 2017-08-15    # 1,782 series x 16 days -> artifacts/forecasts/
uv run uvicorn favorita.api:app                # http://127.0.0.1:8000/docs
curl "http://127.0.0.1:8000/forecast?store_nbr=1&family=DAIRY"
```

```
data/raw/*.csv ──train──▶ artifacts/models/{model.joblib, metadata.json}
                               │
data/raw/test.csv ──predict──▶ artifacts/forecasts/{forecast.parquet, metadata.json} ──▶ FastAPI
```

- **Model:** v1 (LightGBM, design B, G5, 500 trees), refit on 52 weekly cutoffs up to 2017-08-15. `/metadata`
  reports its validation RMSLE (0.3915, 5 folds × 16 days, 2017-05-28 → 2017-08-15) next to the baseline
  (0.4372), plus the folds 1–4 (0.3874) and holdout (0.4079) scores.
- **Batch, not on-the-fly:** `predict` writes the whole 16-day forecast (28,512 rows, all of `test.csv`) once;
  the API only reads that file. It needs no raw data and no feature code at request time, and train and predict
  share one feature pipeline. The limit: a new forecast means re-running `predict` and restarting the server.
- **Train/serve consistency:** `train` records every feature's dtype and category set; `predict` casts its
  features to that schema, and a test fails if the two ever differ.
- **Endpoints:** `GET /health`, `GET /metadata`, `GET /forecast?store_nbr=&family=` (404 for an unknown
  store or family, 422 for invalid input).
- **Limits:** a series with no sales before the cutoff gets 0; validation never scored such series.
  `model.joblib` is a pickle: load only models you trained yourself. This is a local service: no
  authentication, monitoring or retraining schedule, and no deployment (see [Next steps](#next-steps)).

## Limitations

- **One 16-day holdout.** Fold 5 is a single window; it cannot rank steps that differ by 0.001–0.003.
- **Correlated folds.** The five folds are adjacent, share most of their training data and the same series, so
  per-fold deltas show consistency, not statistical significance.
- **The holdout is clean for R4 and R10 only.** Earlier choices (design B over A, the G1–G5 grouping, adding the
  log weekday baseline) were made while looking at all five folds of an earlier 15-day run.
- **No Kaggle score.** By choice the model was not submitted, so the error on the test window
  (2017-08-16 → 08-31) is unmeasured.
- **Point forecasts only:** no prediction intervals.
- **Summer-only validation.** All folds fall in 2017-05-28 → 2017-08-15; they say nothing about December or
  other seasons.
- **Error analysis limits.** Feature importance is LightGBM gain from the final refit, not SHAP and not the fold
  models. The holiday result rests mostly on one national holiday; no "Event" day falls in the window.

## Next steps

Each item was left out of this three-day scope on purpose:

- **Cloud deployment** (Docker image on a managed container service): the forecast is a batch file for a static
  dataset, so a public endpoint would have no user yet; the local API shows the serving design.
- **Two-stage zero / non-zero model for intermittent families:** the most promising next step, since
  low-volume series carry half of the error (R5). The simple versions (a hard zero rule, training-row filters)
  did not pass the tie band.
- **Trend and prediction-interval features:** a short-term trend feature for level shifts, and quantile
  LightGBM or conformal intervals for uncertainty.
- **Per-family models or per-family seasonal features:** would target ramps such as back-to-school. Left out
  because 33 models × 5 folds multiplies training cost and small families risk overfitting; last-year features
  (G6) did not pass the tie band.
- **Sequence and deep learning models** (N-BEATS, N-HiTS, TFT): gradient boosting on lag features is the
  strong tabular reference to beat first, and these models need far more tuning and compute than the scope
  allowed.

## Tech stack

Python · uv · pandas · scikit-learn · LightGBM · MLflow · Optuna · FastAPI · pytest · GitHub Actions
