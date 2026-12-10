# Execution Plan: R9 serving layer (local)

Date: 2026-12-10

## Status

Active

## Outcome

`uv run favorita train` and `uv run favorita predict --cutoff 2017-08-15`
run end to end from the raw CSVs; `uv run uvicorn favorita.api:app` serves
`/forecast` locally; API and train/serve parity tests pass locally and in CI.

## Context

- `SPEC.md` R9 (cut to CLI, local API, CI on 2026-12-10, PR #4).
- Final model (R4): LightGBM, design B (direct), feature group G5 (48
  columns), Optuna refit params from `artifacts/r4/best_params.json`
  (gitignored, so copied into `src/`). Mean RMSLE 0.3881 (std 0.0105) on
  5 folds x 15 days, 2017-06-02 → 2017-08-15; baseline log weekday profile
  0.4348 (`artifacts/r3/summary.csv`). Zero-sales rule not kept; predictions
  clipped at 0.
- `features/presets.build_fold_dataset` builds the training table;
  `build_fold_features` builds the as-of frame for the forecast window when
  given `test.csv` rows (onpromotion known, sales NaN).

## Scope

In scope: `src/favorita/api.py`, `src/favorita/serving.py` (train/predict
logic), `src/favorita/cli.py` + `[project.scripts]`, tests, CI workflow,
README section on serving.

Out of scope: Docker, cloud deployment, auth, monitoring (SPEC R9).

## Approach

1. API reading `artifacts/forecasts/{forecast.parquet,metadata.json}`.
2. `serving.py`: train on all data up to the cutoff, save model + metadata;
   forecast the 15 days after the cutoff with the same feature code.
3. CLI `favorita train|predict`.
4. CI on push and pull request.
5. Real run on the Kaggle data; README section; review.

## Risks And Recovery

- Forecasting with a model whose cutoff differs from the requested cutoff:
  `predict` rejects a cutoff before the model's cutoff (the model has seen
  those days) or after the last sales date (no history).
- Missing test.csv rows give onpromotion = 0 silently: the parity test
  asserts promotions reach the forecast frame.
- test.csv covers 16 days; the model forecasts h = 1..15, so 2017-08-31 is
  not forecast (documented).

## Progress

- [x] 1. API + tests.
- [ ] 2. `serving.py` + parity test.
- [ ] 3. CLI.
- [ ] 4. CI workflow.
- [ ] 5. Real run, README, review.

## Decisions

- 2026-12-10 (auto): the model is saved with joblib (the fitted adapter),
  metadata as JSON next to it — scikit-learn already ships joblib; no new
  dependency.
- 2026-12-10 (auto): series with no sales history before the cutoff (not
  produced by design B) get a forecast of 0, so every store x family in
  test.csv has 15 rows.

## Needs your input

(none)

## Validation

- Focused proof: `tests/test_api.py`, `tests/test_serving.py`.
- End-to-end proof: CLI run on the Kaggle CSVs; `curl` against uvicorn.
- Done command: `uv run pytest -q`.

## Result

(written when the plan completes)
