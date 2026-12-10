# Intelligent Retail Demand Forecasting System

[![CI](https://github.com/tientien01/Intelligent-Retail-Demand-Forecasting-System/actions/workflows/ci.yml/badge.svg)](https://github.com/tientien01/Intelligent-Retail-Demand-Forecasting-System/actions/workflows/ci.yml)

Daily sales forecasting for **Corporación Favorita**, a grocery chain in Ecuador, built on the Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

**Task:** predict `sales` for every (store × product family) pair — 54 stores × 33 families — for the
15 days after the training data ends. **Metric:** RMSLE.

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

### What I fixed

An earlier version of this README reported RMSLE **0.377** for LightGBM. Those features were built on the
full panel and the folds were sliced afterwards, so inside a 15-day window `sales_lag_1`, the rolling
statistics and the transaction lags read actual values from earlier days of the same window. The score
measured one-day-ahead accuracy, and its error did not grow with the horizon. The fix hides everything
after the cutoff before features are built, and a regression test guards it. The honest score is 0.392, 9.8% better than the best simple baseline, and 0.388 (10.8%) after tuning.

Limits: scores are offline validation only; no Kaggle leaderboard score is reported. Notebooks 02 still
use the old, leaky feature builders and are kept only as a record of the exploration.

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

## Repository layout

```
notebooks/
  00_understanding_data.ipynb       data dictionary: what every file and column means
  01_data_exploration_and_EDA.ipynb exploratory analysis
  02a_features_ridge.ipynb          feature ablation with Ridge
  02b_features_lightgbm.ipynb       feature ablation with LightGBM
  03_model_selection.ipynb          baselines, validation contract, model selection, R4 ablation
src/favorita/
  data/         loading and schema checks
  features/     calendar, history (lags/rolling), external, presets
  models/       baselines, linear and tree-based models, factory
  validation/   rolling-origin fold contracts
  evaluation/   RMSLE, MAE, RMSE, bias
  tracking/     MLflow integration
  tuning/       Optuna runner
  serving.py    train the final model, forecast the next 15 days
  cli.py        `favorita train` / `favorita predict`
  api.py        local FastAPI app serving the forecast file
tests/          pytest suite
```

## Getting started

```bash
uv sync                 # creates .venv from uv.lock (pip users: pip install -r requirements.txt && pip install -e .)
# download the competition CSVs into data/raw/
uv run pytest -q
```

Then start Jupyter with `uv run jupyter lab` (or pick the `.venv` kernel in VS Code) and run the notebooks in order.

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
  retraining schedule, and no deployment (see Next steps in `SPEC.md`).

## Tech stack

Python · uv · pandas · scikit-learn · LightGBM · MLflow · Optuna · FastAPI · pytest · GitHub Actions
