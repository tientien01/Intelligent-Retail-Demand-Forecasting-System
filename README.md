# Intelligent Retail Demand Forecasting System

Daily sales forecasting for **Corporación Favorita**, a grocery chain in Ecuador, built on the Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

**Task:** predict `sales` for every (store × product family) pair — 54 stores × 33 families — for the
15 days after the training data ends. **Metric:** RMSLE.

**In short:** the final LightGBM model scores RMSLE **0.388** against **0.435** for the best simple baseline
(5 folds × 15 days, 2017-06-02 → 2017-08-15), after a leakage bug that had made an earlier score look like
0.377 was found and fixed. It is reliable for staple families and large stores, and weak on low-volume
lines and on seasonal ramps it has not seen yet ([Where the model fails](#where-the-model-fails-r5)). A CLI
and a local API serve its 15-day forecast ([Serving the forecast](#serving-the-forecast)).

## Results

Every number below comes from `notebooks/03_model_selection.ipynb`, which calls
`favorita.experiments.r3_results` (model comparison, `artifacts/r3/summary.csv`) and
`favorita.experiments.r4_ablation` (improvements from v1, `artifacts/r4/ablation.csv`). Scores are mean RMSLE over 5
rolling-origin folds (15-day forecast windows from 2017-06-02 to 2017-08-15), 26,730 rows per fold
(1,782 series × 15 days), with every model scored on the same rows. "vs. baseline" is the change
against the best of the 8 baselines, the log weekday profile.

| Model | Features | RMSLE | Std | Fold range | vs. baseline |
|---|---|---:|---:|---|---:|
| Global mean | – | 3.394 | 0.015 | 3.380–3.418 | |
| Store × family mean | – | 0.687 | 0.016 | 0.665–0.706 | |
| Naive (last value before the cutoff) | – | 0.620 | 0.033 | 0.570–0.659 | |
| Lag 28 / 14 / 7 (latest same-phase value) | – | 0.563 / 0.546 / 0.543 | ≈ 0.04 | | |
| Seasonal average (mean of the last 4 same weekdays) | – | 0.461 | 0.041 | 0.421–0.529 | +5.9% |
| **Log weekday profile** (14-day log level + 56-day log weekday profile) | – | **0.435** | 0.049 | 0.401–0.522 | – |
| Ridge | G1 calendar | 0.765 | 0.023 | 0.748–0.805 | +76.0% |
| Ridge | G2 + sales history | 0.449 | 0.031 | 0.423–0.503 | +3.3% |
| Ridge | G3 + weekday, intermittency | 0.434 | 0.037 | 0.404–0.498 | −0.1% |
| Ridge | G4 + external (holidays, oil, transactions, store) | 0.434 | 0.037 | 0.403–0.498 | −0.3% |
| Ridge | G5 + promotions | 0.432 | 0.036 | 0.402–0.494 | −0.6% |
| LightGBM | G1 calendar | 0.542 | 0.110 | 0.452–0.710 | +24.7% |
| LightGBM | G2 + sales history | 0.411 | 0.032 | 0.384–0.465 | −5.4% |
| LightGBM | G3 + weekday, intermittency | 0.410 | 0.035 | 0.382–0.469 | −5.7% |
| LightGBM | G4 + external (holidays, oil, transactions, store) | 0.412 | 0.038 | 0.386–0.478 | −5.3% |
| **LightGBM (v1)** | **G5 + promotions** | **0.392** | **0.009** | **0.386–0.407** | **−9.8%** |
| LightGBM, design A | long lags (≥ 16 days), all features | 0.403 | 0.022 | 0.385–0.439 | −7.3% |

Error by forecast day (RMSLE, folds pooled):

| Day | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Log weekday profile | 0.429 | 0.433 | 0.428 | 0.424 | 0.424 | 0.462 | 0.446 | 0.455 |
| LightGBM v1 | 0.375 | 0.389 | 0.390 | 0.389 | 0.383 | 0.401 | 0.404 | 0.399 |

Findings:

- A simple baseline on the log scale is hard to beat: the log weekday profile (0.435) is 0.026 better than
  the plain seasonal average. It was added after review showed the arithmetic baseline flattered the model.
- LightGBM v1 beats it by 0.043 (−9.8%) and is the most stable model across folds. Ridge only ties it
  (−0.6%): the gain comes from interactions between promotions, stores and families.
- Sales history carries most of LightGBM's gain. Weekday and intermittency statistics and external signals
  (holidays, oil, transactions, store metadata) change the score by less than the spread across folds.
- Promotions give the last step (0.412 → 0.392), but mostly in fold 5 (2017-08-01 → 08-15: 0.478 → 0.407);
  in folds 1–4 the gain is about 0.006. Treat it as real but window-dependent.
- Design B (features as of the cutoff plus the horizon `h`) beats design A (long lags) by 0.010 and is
  far more stable across folds (std 0.009 vs 0.022).
- Error rises from about 0.375 on day 1 to about 0.40 on days 11–15 (not strictly every day), as an honest
  15-day forecast should.

### Measured improvement from v1 (R4)

Starting from v1, each step changes one thing and is compared with the last kept step on the same 5 folds
and rows (`favorita.experiments.r4_ablation`, `artifacts/r4/ablation.csv`). Every free choice (the zero
window N, the Optuna parameters) was made on folds 1–4 only; fold 5 (2017-08-01 → 08-15) is the holdout. A
step is kept when its mean RMSLE drops by more than 0.002 **and** its fold-5 RMSLE does not rise, so fold 5
takes part in the keep decision but never in choosing N or parameters.

| Step | RMSLE | Std | Fold 5 (holdout) | vs. v1 | vs. baseline | Kept |
|---|---:|---:|---:|---:|---:|:---:|
| Reference: design A (long lags) | 0.4029 | 0.0220 | 0.4067 | +0.0105 | −7.3% | – |
| 1. Design B, G5 (v1) | 0.3924 | 0.0089 | 0.4065 | – | −9.8% | ✓ |
| 2. Zero-sales rule (N = 28 days) | 0.3934 | 0.0111 | 0.4117 | +0.0010 | −9.5% | ✗ |
| 3. G6 encodings (last-year sales, family and store means) | 0.3916 | 0.0103 | 0.4058 | −0.0007 | −9.9% | ✗ |
| **4. Optuna-tuned LightGBM (G5)** | **0.3881** | **0.0105** | **0.4030** | **−0.0043** | **−10.8%** | ✓ |
| 5. Ridge + LightGBM, average in log space | 0.4010 | 0.0224 | 0.4378 | +0.0086 | −7.8% | ✗ |

- **Tuning is the only step that pays**, and only a little: −0.0043 on the mean, better on every fold, and
  −0.0035 on the holdout fold that the search never saw. The gain is smaller than the spread across folds
  (std ≈ 0.009). Optuna ran 21 trials before its 45-minute cap; the refit reproduces the best trial's
  scores on folds 1–4 exactly, and the full parameters are in `artifacts/r4/best_params.json`.
- **The zero-sales rule** zeroes 96–111 series per fold and changes folds 1–4 by less than 0.0002,
  because v1 already predicts close to 0 for series with 4 weeks of zero sales. In fold 5, 7 of those
  series sold again, 255 units in total (4–34 in folds 1–4), and a hard 0 costs more under RMSLE than it
  saves.
- **G6 encodings** move the score by less than the tie band: the existing history features already carry
  that signal.
- **Averaging with Ridge** hurts on every fold, most on fold 5 (0.4378), where Ridge itself is weak (0.494).

**Final model:** LightGBM on design B with the 48 G5 features and the tuned parameters, RMSLE **0.388**
(5 folds × 15 days, 2017-06-02 → 2017-08-15), 10.8% better than the log weekday profile baseline.

Reproduce: `uv run python -m favorita.experiments.r4_ablation` (about 55 minutes, mostly Optuna; needs
`artifacts/r3` from the R3 run).

### How the validation works

- For each fold, sales, transactions and oil prices dated after the cutoff (`train_end`) are hidden before
  any feature is built. Calendar, holidays, store metadata and promotions are known in advance and stay
  visible.
- **Design B** builds features "as of the cutoff" and adds the horizon `h` (1–15). Its training rows come
  from 52 weekly cutoffs before `train_end`, with every target on or before `train_end`. **Design A**
  builds one panel in which every history feature ends at least 16 days before the target day.
- LightGBM (500 trees, learning rate 0.05, 31 leaves, seed 42, deterministic) and Ridge (alpha 1.0) both
  train on `log1p(sales)` over the same 52-week span of target dates. Baselines use all history up to the
  cutoff.
- The A vs B comparison is between two complete designs: B has about twice as many training rows (each
  target date appears under several cutoffs) and a different feature set (no yearly lag).
- `tests/test_leakage.py` changes every sales, transaction and oil value after the cutoff and asserts that
  no validation feature changes, for both designs.

Reproduce: `uv run python -m favorita.experiments.r3_results` (about 12 minutes on a laptop), or run
notebook 03.

### The leakage bug: found, why it mattered, fixed, what it cost

- **Found.** An earlier version of this README reported RMSLE **0.377** for LightGBM. A review of the feature
  code found the bug; the symptom that confirms it is the error by forecast day, which did not grow with the
  horizon, something a real 15-day forecast cannot do.
- **Why it mattered.** Features were built once on the full panel and the folds were sliced afterwards. Inside
  a 15-day window, `sales_lag_1`, the rolling statistics and the transaction lags read actual sales from
  earlier days of the same window. The score measured one-day-ahead accuracy, which is not the task, and the
  comparison with the baselines (which only see data up to the cutoff) was unfair.
- **Fixed.** Each fold now hides sales, transactions and oil after its cutoff *before* any feature is built,
  and features are computed "as of the cutoff" (design B). `tests/test_leakage.py` changes every value after
  the cutoff and fails if any validation feature moves.
- **What it cost.** The honest v1 score is 0.392 instead of 0.377, and its lead over the baseline shrank to
  9.8%. Review of the same code also showed that the arithmetic seasonal baseline flattered the model, so the
  log weekday profile baseline was added. After tuning, the final score is 0.388 (10.8% better).

## Where the model fails (R5)

`notebooks/04_error_analysis.ipynb` splits the final model's validation error (5 folds × 15 days,
2017-06-02 → 2017-08-15, against the log weekday profile baseline). Every table comes from
`favorita.evaluation.error_analysis`. Groupings that depend on sales use only data up to each fold's cutoff.

![Error by series volume](docs/figures/r5_error_by_volume.png)

**Volume explains the error better than any other split.** Series that sell 1–10 units a day are 22% of rows
but 50% of the squared log error, and they are under-forecast by 28% in total. Series selling 100 or more a
day are 38% of rows and 10% of the error. The model beats the baseline in every volume bucket.

![Forecast versus actual for three series](docs/figures/r5_forecast_vs_actual.png)

**Three typical series.** The largest series (store 45, GROCERY I) follows the weekly cycle with RMSLE 0.119.
A low-volume series (store 23, PET SUPPLIES, about 4 a day) gets a smooth level and misses the day-to-day
spikes. SCHOOL AND OFFICE SUPPLIES shows the one systematic failure: the back-to-school ramp starts inside the
window, and the forecast reaches only about 25% of the family's actual volume.

![Error by forecast day](docs/figures/r5_error_by_horizon.png)

**Error grows with the horizon**, from 0.370 on days 1–2 to 0.402 on day 12. The lead over the baseline
stays between 0.040 and 0.064 on every day. The baseline's spike on day 11 is the 2017-08-11 national
holiday in fold 5.

What a store planner should take from this:

1. **Trust it for staples and large stores.** GROCERY I, PRODUCE, DAIRY and BREAD/BAKERY have RMSLE
   0.13–0.15 and a total volume error within ±3%.
2. **Read low-volume lines as a range, not a number.** They carry half of the error and are under-forecast;
   order them with safety stock.
3. **Do not trust it before a seasonal ramp it has not seen.** Seasonal campaigns need a planner override.
4. **Expect wider error further out.** The day-1 to day-12 gap (0.03) is larger than the whole gain from
   tuning (0.004), so a fresh forecast matters more than parameter tuning.
5. **Holidays are less accurate (0.427 vs 0.387 on normal days) but far better than the baseline (0.547).**
   Most holiday rows come from one date, so read that result with care.

The model mostly forecasts "the recent level, shaped by the weekday". The six sales-history features hold 97%
of LightGBM's gain, and `sales_mean_7` alone holds 59%. That explains both its accuracy on stable staples and
its blindness to seasonal shifts.

## Approach

1. **Understanding & EDA** — dataset semantics (transferred holidays, bridge/work days, paydays on the 15th
   and month end, the April 2016 earthquake) and exploratory analysis.
2. **Feature engineering** — calendar features, sales history as of the cutoff (last value, means, spread,
   zero rate, same-weekday mean, days since last sale), holidays (transferred, regional and local rules),
   oil, store transactions, store metadata and promotions, compared in cumulative groups G1 → G5.
3. **Leakage-free validation** — rolling-origin folds with a 15-day horizon matching the competition;
   sales, transactions and oil after each fold's cutoff are hidden before features are built, and a
   regression test proves it (see Results).
4. **Benchmarking** — eight baselines, Ridge and LightGBM through one model factory, all models on
   `log1p(sales)`, scored on identical rows by one reproducible runner.
5. **Measured improvement** — one change at a time from v1, choices made on folds 1–4, fold 5 as holdout (R4).
6. **Error analysis** — where and why the final model fails, in business terms (R5).
7. **Serving** — `favorita train` / `favorita predict` and a local FastAPI app over the batch forecast (R9).

## Repository layout

```
notebooks/
  00_understanding_data.ipynb       data dictionary: what every file and column means
  01_data_exploration_and_EDA.ipynb exploratory analysis
  02a_features_ridge.ipynb          feature ablation with Ridge
  02b_features_lightgbm.ipynb       feature ablation with LightGBM
  03_model_selection.ipynb          baselines, validation contract, model selection, R4 ablation
  04_error_analysis.ipynb           error by family, store, horizon, holidays, volume; findings
src/favorita/
  data/         loading and schema checks
  features/     calendar, history (lags/rolling), external, presets
  models/       baselines, linear and tree-based models, factory
  validation/   rolling-origin fold contracts
  evaluation/   RMSLE, MAE, RMSE, bias; error analysis by group
  experiments/  R1/R3/R4 runners that produce every reported number
  tracking/     MLflow integration
  tuning/       Optuna runner
  serving.py    train the final model, forecast the next 15 days
  cli.py        `favorita train` / `favorita predict`
  api.py        local FastAPI app serving the forecast file
tests/          pytest suite
docs/           plans, decisions, figures used in this README
```

## Getting started

```bash
uv sync                 # creates .venv from uv.lock (pip users: pip install -r requirements.txt && pip install -e .)
# download the competition CSVs into data/raw/
uv run pytest -q
```

Reproduce every reported number, in order:

```bash
uv run python -m favorita.experiments.r3_results     # ~12 min: baselines, Ridge, LightGBM -> artifacts/r3/
uv run python -m favorita.experiments.r4_ablation    # ~55 min: R4 steps, Optuna -> artifacts/r4/
uv run favorita train                                 # ~75 s: final model -> artifacts/models/ (needed by notebook 04)
```

Then start Jupyter with `uv run jupyter lab` (or pick the `.venv` kernel in VS Code) and run notebooks 03 and 04.
Notebooks 00–02 are exploration and do not need the runners.

## Serving the forecast

```bash
uv run favorita train                          # ~75 s: final model on all data up to 2017-08-15
uv run favorita predict --cutoff 2017-08-15    # 1,782 series x 15 days -> artifacts/forecasts/
uv run uvicorn favorita.api:app                # http://127.0.0.1:8000/docs
curl "http://127.0.0.1:8000/forecast?store_nbr=1&family=DAIRY"
```

```
data/raw/*.csv ──train──▶ artifacts/models/{model.joblib, metadata.json}
                               │
data/raw/test.csv ──predict──▶ artifacts/forecasts/{forecast.parquet, metadata.json} ──▶ FastAPI
```

- **Model:** the R4 winner (LightGBM, design B, feature group G5, Optuna parameters), refit on 52 weekly
  cutoffs up to 2017-08-15. `/metadata` reports its validation RMSLE (0.3881) next to the baseline (0.4348).
- **Batch, not on-the-fly:** `predict` writes the whole 15-day forecast once; the API only reads that file.
  The API needs no raw data and no feature code at request time, and train and predict share one feature
  pipeline. The limit: a new forecast means re-running `predict` and restarting the server.
- **Train/serve consistency:** `train` records every feature's dtype and category set; `predict` casts its
  features to that schema, and a test fails if the two ever differ.
- **Endpoints:** `GET /health`, `GET /metadata`, `GET /forecast?store_nbr=&family=` (404 for an unknown
  store or family, 422 for invalid input).
- **Limits:** test.csv covers 16 days but the model forecasts 15, so 2017-08-31 is not forecast. A series
  with no sales before the cutoff gets 0; validation never scored such series. `model.joblib` is a pickle:
  load only models you trained yourself. This is a local service: no authentication, monitoring or
  retraining schedule, and no deployment (see [Next steps](#next-steps)).

## Limits

- **Offline validation only.** No Kaggle leaderboard score is reported; the competition is used as a problem
  statement. All scores come from 5 folds in summer 2017 (2017-06-02 → 2017-08-15), so they say nothing
  about December or other seasons.
- **Selection used the validation window.** Optuna and the zero-rule window were chosen on folds 1–4; fold 5 is
  the only untouched check, and the tuning gain (0.004) is smaller than the spread across folds (std ≈ 0.009).
- **Error analysis limits.** Feature importance is LightGBM gain from the final refit, not SHAP and not the fold
  models. The holiday result rests mostly on one national holiday; no "Event" day falls in the window.
- **Old notebooks.** Notebooks 02a/02b still use the old, leaky feature builders and are kept only as a record
  of the exploration; their scores are not valid 15-day results.
- **Not a production system.** See the serving limits above.

## Next steps

Each item was left out of this three-day scope on purpose:

- **Cloud deployment** (Docker image on a managed container service): the forecast is a batch file for a static
  dataset, so a public endpoint would have no user yet; the local API shows the serving design.
- **Two-stage zero / non-zero model for intermittent families:** the most promising next step, since
  low-volume series carry half of the error (R5). The simplest version, a hard zero rule, did not pay in R4.
- **Per-family models or per-family seasonal features:** would target ramps such as back-to-school. Left out
  because 33 models × 5 folds multiplies training cost, and small families risk overfitting; last-year
  features (G6) did not pass the tie band overall in R4.
- **Sequence and deep learning models** (N-BEATS, N-HiTS, TFT): gradient boosting on lag features is the
  strong tabular reference to beat first, and these models need far more tuning and compute than the scope
  allowed.

## Tech stack

Python · uv · pandas · scikit-learn · LightGBM · MLflow · Optuna · FastAPI · pytest · GitHub Actions
