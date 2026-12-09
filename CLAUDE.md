# CLAUDE.md

Demand forecasting for Corporación Favorita (Kaggle "Store Sales – Time Series Forecasting"):
predict daily `sales` per (store_nbr, family) for the 15 days after train ends. Metric: RMSLE.

## Commands
- Done check: `python -m pytest -q` (must pass before any commit)
- Install: `pip install -r requirements.txt`

## Layout
- `src/favorita/`: reusable pipeline (data, features, models, evaluation, tracking, tuning)
- `notebooks/`: exploration and experiments, numbered by stage; logic that a later stage reuses moves into `src/`
- `data/` (gitignored): raw Kaggle CSVs and processed parquet files; never commit data

## Conventions
- Code, docs and commit messages in English; Conventional Commits; never commit to `main`
- No leakage: features for day t use only data available before the forecast window; validate with a time-based split
- Every reported score names its baseline and validation window
