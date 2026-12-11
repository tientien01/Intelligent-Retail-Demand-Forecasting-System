# Execution Plan: Notebook overhaul (00-04) after the 2026-12-11 review

Date: 2026-12-11

## Status

Active

## Outcome

Notebooks 00-04 and the README tell one consistent, leak-free story on a 16-day horizon:
every finding from the five-reviewer audit (2026-12-11) is either fixed or written down as a
known limitation, every score names its baseline and validation window, and `uv run pytest -q`
passes.

## Context

- Authority: `CLAUDE.md` (no leakage, time-based split, score names baseline + window).
- Review findings: five read-only reviews of 01, 02a/02b, 03, 04 and the series as a whole
  (session of 2026-12-11; the key items are copied into Approach below).
- Earlier deferred plan (memory `project-pending-horizon16-and-02-rewrite`): Part 1 horizon 16,
  Part 2 rewrite 02 as leak-free EDA-driven experiments. This plan absorbs both.
- Code: `src/favorita/config.py:38`, `features/direct.py:31-40` (`training_cutoffs`),
  `experiments/r1_designs.py`, `r3_results.py`, `r4_ablation.py`, `serving.py`, `tuning/`.

## Scope

In scope:

- HORIZON 15 -> 16 everywhere (one constant), training cutoffs aligned to the forecast weekday.
- Re-run R3 and R4; re-execute 03 and 04; retrain the serving model.
- Replace 02a/02b with one leak-free `02_feature_experiments.ipynb` driven by a tested runner.
- Fairness fixes in R4: Ridge alpha search, ensemble weight chosen without the holdout,
  `n_estimators` (or early stopping) in the Optuna space.
- 04: promo / zero-actual breakdowns, worst-series table, residual plot, error in units,
  explicit "no prediction intervals" limitation, corrected Finding 3.
- 01: title, goal, TOC, "finding -> decision -> where used" table, number fixes, figure fix,
  appendix for raw/duplicate cells, real validation scheme in 10.2.10.
- 00 -> `00_data_dictionary.ipynb`.
- README: linked notebook table with headline results, glossary, updated numbers.

Out of scope:

- Kaggle submission (user decision 2026-12-11).
- Prediction intervals / quantile models (listed as future work only).
- New model families beyond Ridge / LightGBM / baselines.

## Approach

Order is chosen so each expensive run happens once.

1. **Horizon + cutoff alignment** (branch `fix/horizon-16`).
   Test-author first: tests that training cutoffs fall on the same weekday as `train_end`,
   that `cutoff + horizon <= train_end`, and that HORIZON is 16 in config, serving, CLI/API.
   Then one constant `config.HORIZON = 16`; last training cutoff = `train_end - 7*ceil(h/7)`
   (21 days for h=16). Re-run R3 (~20 min). Record old vs new numbers.
2. **New 02 feature experiments** (branch from 1). Runner in `src/favorita/experiments/`
   with tests; same folds, rows and baseline (log weekday profile) as 03; one change per step
   on top of LightGBM G5 design B, keep rule written before results. Candidates from EDA:
   drop leading zeros / closures / dead series from training; pay-cycle features; relative
   promotion; earthquake flag + MEATS store-39 cap; Ridge-only one-hot weekday/day-of-month.
   Notebook only reads artifacts; feature dictionary with leakage status per group.
   02a/02b removed (stay in git history).
3. **R4 fairness + re-run** (branch from 2). Ridge alpha search, ensemble weight picked
   on selection folds only, trees in the Optuna space; kept 02 features enter the chain.
   Re-run R4 (~1-1.5 h). Paired per-fold delta tables. Retrain serving model.
4. **03 and 04 text** after re-execution: holdout wording, runtime column, figure titles,
   new 04 breakdowns and corrected findings.
5. **01 and 00**: structure, summary table, number fixes, appendix, data dictionary.
6. **README**: notebook table, glossary, numbers; independent branch review; then HALT for
   push / PR (needs the user).

## Risks And Recovery

- Numbers may get worse after the fixes. That is the honest result; report old vs new.
- Compute time (~2 h total): runs go in the background; a bad run is discarded by
  re-running, never by editing numbers.
- Notebook JSON edits can break outputs: edit with scripts, re-execute top to bottom, diff.
- Rollback: each phase is its own branch and commits; nothing touches `main` without a PR.

## Progress

- [x] 1a. Horizon 16 + cutoff alignment + tests (c419bc9)
- [x] 1b. R3 re-run at h16 (LightGBM G5 0.3948 vs LWP 0.4372; old h15: 0.3924 vs 0.4348)
- [x] 1c. Cutoff alignment measured and reverted (+0.0019 on folds 1-4)
- [x] 1d. R3 re-run with final cutoff rule: LightGBM G5 0.3915 vs LWP 0.4372 (5x16 days, 2017-05-28..08-15)
- [x] 2a. R10 runner + R4 fairness code + tests (merged, 216 passed)
- [x] 2b. Independent review (no leakage; H1 stale R3 handled by run order). R10 run: no EDA step kept (best rel_promo -0.0009 on folds 1-4)
- [x] 2c. 02 notebook, remove 02a/02b (60d03a3)
- [x] 3a. R4 fairness code (merged with R10)
- [x] 3b. R4 re-run: no step kept; final = v1 LightGBM G5 0.3915 (folds 1-4 0.3874, fold 5 0.4079 vs LWP 0.5244); serving switched + retrained (7febf00)
- [x] 4. 03 / 04 re-execution and text (8b0c908, 01a7d3f)
- [x] 5. 01 restructure, 00 data dictionary (ee6ce37, 33feb84)
- [x] 6. README/SPEC (ad15e3b, c8c0f28); final independent review: all notebooks 4-5 on A-H, numbers consistent; round-1 fixes (1544237)
- [ ] 7. User: CLAUDE.md horizon line; push branch + PR

## Decisions

- 2026-12-11 (user): fix horizon 16 and cutoff weekday now, before any text fix.
- 2026-12-11 (user): rewrite 02a/02b as one leak-free 02 notebook.
- 2026-12-11 (user): no Kaggle submission.
- 2026-12-11 (user): 00 becomes `00_data_dictionary.ipynb`.
- 2026-12-11 (auto): one R4 run at the end of phase 3, after the 02 features are decided —
  avoids running Optuna twice.

- 2026-12-11 (user): plan approved (Gate 1).
- 2026-12-11 (user): every keep/drop decision in 02 and R4 (features, steps, Optuna,
  ensemble weight) uses folds 1-4 only; fold 5 is reported, never used to decide.
- 2026-12-11 (auto): last training cutoff = `train_end - 7*ceil(h/7)` (21 days for h=16) —
  same weekday as the forecast cutoff; costs 5 days of the most recent training targets.
- 2026-12-11 (auto): old R3/R4 outputs copied to `artifacts/r3_h15_baseline`,
  `artifacts/r4_h15_baseline` for the old-vs-new comparison.

- 2026-12-11 (auto): Phase 2/3 design forks per the Architect blueprint — training filters as
  three separate steps; earthquake as an as-of history flag (reported "not applicable" if it flags
  no row); dead-series window fixed at 28 days; Ridge one-hot compared on R3 rows;
  `n_estimators` in the Optuna space with a median pruner instead of early stopping.
- 2026-12-11 (auto): R4 keep rule loses its fold-5 veto (user's folds 1-4 rule); shared
  `experiments/ablation.py` used by R10 and R4.

- 2026-12-11 (auto, measured): weekday-aligned training cutoffs rejected — LightGBM G5 at h16,
  folds 1-4 mean 0.3893 aligned vs 0.3874 with `train_end - horizon` (+0.0019, inside the tie band,
  and worse); fold 5 0.4170 vs 0.4079. Inferred cause: aligned rule drops the 5 most recent
  training days. Reverted; tests now pin `last = train_end - horizon`.

- 2026-12-11 (auto): final model = v1 LightGBM G5, not Optuna. Optuna was -0.0015 on folds 1-4
  (inside the 0.002 tie band) and better on fold 5 (0.4047 vs 0.4079), but adopting it after
  seeing the holdout would break the user's fold-5 rule. Reported in 03 as "tried, not kept".

## Needs your input

- [ ] 2026-12-12 — CLAUDE.md (authority) line 4 says "the 15 days after train ends"; code and
  notebooks now use 16 (the Kaggle test set). Options: (a) change it to 16 days; (b) leave it.
  Recommend (a): the authority file would otherwise contradict the code. Blocks: nothing.

## Validation

- Focused proof: new tests for HORIZON and cutoff weekday; runner tests for 02.
- End-to-end proof: R3/R4 summaries re-generated; notebooks 01-04 executed top to bottom
  with no errors; every score in README matches an artifact.
- Done command: `uv run pytest -q`

## Result

Branch `fix/horizon-16` (not pushed). `uv run pytest -q`: 225 passed.
- Horizon 16 everywhere in code/notebooks/README/SPEC (CLAUDE.md parked for the user).
- Final model v1 LightGBM G5: 0.3874 vs 0.4154 (log weekday profile) on folds 1-4,
  0.4079 vs 0.5244 on fold 5; 5 x 16-day folds 2017-05-28..08-15.
- Measured negative results: weekday-aligned cutoffs, 7 EDA features (R10), zero rule, G6,
  Optuna, Ridge+LightGBM blend: none passed the 0.002 tie band on folds 1-4.
- Limits: one 16-day holdout, correlated folds, early design choices saw an overlapping
  15-day fold, no Kaggle score, no prediction intervals.
