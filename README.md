# Intelligent Retail Demand Forecasting System

Daily sales forecasting for **Corporación Favorita**, a grocery chain in Ecuador, built on the Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

**Task:** predict `sales` for every (store × product family) pair — 54 stores × 33 families — for the
15 days after the training data ends. **Metric:** RMSLE.

## Results

### Leakage-free 15-day validation

Every score below is mean RMSLE over 5 rolling-origin folds: 15-day forecast windows
from 2017-06-02 to 2017-08-15, 26,730 rows per fold (1,782 series × 15 days), every
model scored on the same rows.

| Model | Design | RMSLE | Std across folds | vs. seasonal average |
|---|---|---:|---:|---:|
| Global mean | – | 3.394 | 0.015 | |
| Store × family mean | – | 0.687 | 0.016 | |
| Naive (last value before the cutoff) | – | 0.620 | 0.033 | |
| Lag 7 / 14 / 28 (latest same-phase value) | – | 0.543 / 0.546 / 0.563 | ≈ 0.04 | |
| Seasonal average, 4 same weekdays (best baseline) | – | 0.461 | 0.041 | – |
| LightGBM | A: long lags (≥ 16 days) | 0.403 | 0.022 | −12.5% |
| **LightGBM** | **B: as of the cutoff + horizon** | **0.392** | **0.009** | **−14.8%** |

How the validation works:

- For each fold, sales, transactions and oil prices dated after the cutoff
  (`train_end`) are hidden before any feature is built. Calendar, holidays, store
  metadata and promotions are known in advance and stay visible.
- **Design A** builds one panel in which every history feature ends at least 16 days
  before the target day, so it never reaches into a 15-day forecast window.
- **Design B** builds features "as of the cutoff" and adds the horizon `h` (1–15) as a
  feature. Its training rows are built the same way from 52 weekly cutoffs before
  `train_end`, with targets on or before `train_end`.
- Both use LightGBM (500 trees, learning rate 0.05, 31 leaves, seed 42) on `log1p(sales)`,
  trained on the same 52-week span of target dates. Baselines fit on all history up
  to the cutoff.
- The comparison is between two complete designs, not between one isolated factor.
  B has about twice as many training rows (each target date appears under several
  cutoffs) and a different feature set (no yearly lag).
- `tests/test_leakage.py` changes every sales, transaction and oil value after the
  cutoff and asserts that no validation feature changes, for both designs.
- Error grows with the horizon, as it should: design B scores 0.375 on day 1 and
  0.40 on days 11–15.

Reproduce with `uv run python -m favorita.experiments.r1_designs` (about 5 minutes on a laptop).
Design B is kept.

### Earlier results (leaked, kept for the record)

The table below came from a pipeline that built lag features on the full panel, so
inside a 15-day window they read actual sales from earlier days of the same window.
It measures one-day-ahead accuracy, not a 15-day forecast, and will be replaced by
the full post-fix comparison.

| Model | Features | RMSLE | vs. best baseline |
|---|---|---:|---:|
| Global mean | – | 3.393 | |
| Naive (last value) | – | 0.620 | |
| Seasonal average (best baseline) | – | 0.461 | – |
| Ridge | calendar only | 0.930 | worse |
| Ridge | + sales lags | 0.429 | −6.9% |
| Ridge | + rolling statistics | 0.412 | −10.7% |
| LightGBM | calendar only | 0.507 | worse |
| LightGBM | + sales lags | 0.392 | −14.9% |
| LightGBM | + rolling statistics | 0.379 | −17.8% |
| LightGBM | + external (oil, holidays, transactions) | 0.379 | −17.8% |
| **LightGBM** | **+ promotion history** | **0.377** | **−18.2%** |

Findings:

- Lag and rolling features drive almost all of the gain; external signals (oil price, holidays, transactions)
  add no measurable improvement on top of them.
- Error is stable across folds (Ridge champion: 0.402–0.420) and does not grow with forecast horizon
  (day 2: 0.393, day 11: 0.422, day 15: 0.412).

Limits: scores are offline validation only; no Kaggle leaderboard score is reported yet. The model artifact
in `artifacts/models/` is the Ridge champion (`ridge_with_rolling`), not the best LightGBM.

## Approach

1. **Understanding & EDA** — dataset semantics (transferred holidays, bridge/work days, paydays on the 15th
   and month end, the April 2016 earthquake) and exploratory analysis.
2. **Feature engineering** — calendar and cyclic features, sales lags (1/7/14/28 days), rolling statistics,
   oil price, holiday/event flags, store transactions, store metadata, promotion history.
   Feature sets are built incrementally (F1 → F5) and compared on the same folds.
3. **Leakage-free validation** — rolling-origin folds with a 15-day horizon matching the competition;
   sales, transactions and oil after each fold's cutoff are hidden before features are built, and a
   regression test proves it (see Results).
4. **Benchmarking** — naive/seasonal baselines, Ridge and LightGBM through one model factory;
   experiments tracked with MLflow; an Optuna runner is in place for tuning.

## Repository layout

```
notebooks/
  00_understanding_data.ipynb       dataset semantics
  01_data_exploration_and_EDA.ipynb exploratory analysis
  02_feature_linear_model.ipynb     feature ablation with Ridge
  02_feature_tree_based_model.ipynb feature ablation with LightGBM
  03_model_selection.ipynb          baselines, validation contract, model selection
src/favorita/
  data/         loading and schema checks
  features/     calendar, history (lags/rolling), external, presets
  models/       baselines, linear and tree-based models, factory
  validation/   rolling-origin fold contracts
  evaluation/   RMSLE, MAE, RMSE, bias
  tracking/     MLflow integration
  tuning/       Optuna runner
tests/          pytest suite
```

## Getting started

```bash
uv sync                 # creates .venv from uv.lock (pip users: pip install -r requirements.txt && pip install -e .)
# download the competition CSVs into data/raw/
uv run pytest -q
```

Then start Jupyter with `uv run jupyter lab` (or pick the `.venv` kernel in VS Code) and run the notebooks in order.

## Tech stack

Python · uv · pandas · scikit-learn · LightGBM · CatBoost · MLflow · Optuna · pytest
