# Intelligent Retail Demand Forecasting System

Daily sales forecasting for **Corporación Favorita**, a grocery chain in Ecuador, built on the Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

**Task:** predict `sales` for every (store × product family) pair — 54 stores × 33 families — for the
15 days after the training data ends. **Metric:** RMSLE.

## Results

All scores are mean RMSLE over the same 5-fold rolling-origin validation
(15-day horizon per fold, validation windows 2017-06-02 → 2017-08-15, 133,650 rows).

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
3. **Leakage-safe validation** — rolling-origin folds with a 15-day horizon matching the competition;
   features for a forecast day use only data available before the forecast window.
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
