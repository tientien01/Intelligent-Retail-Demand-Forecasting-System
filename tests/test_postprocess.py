"""R4 acceptance tests: post-processing of saved predictions.

Source: docs/plans/active/r4-measured-improvement.md, "Contracts (Lead,
2026-12-10)" items 1-3. Imports of the code under test happen inside each
test so one missing function does not hide the others.
"""

import numpy as np
import pandas as pd
import pytest

from favorita.validation.folds import build_validation_folds

PRED_COLUMNS = [
    "fold_id", "model_name", "date", "store_nbr", "family",
    "y_true", "y_pred", "y_pred_clipped", "horizon_day",
]
KEY = ["fold_id", "date", "store_nbr", "family"]


def _pred_rows(rows) -> pd.DataFrame:
    """rows: (fold_id, date, store_nbr, family, y_true, y_pred, horizon_day)."""

    frame = pd.DataFrame(
        rows, columns=["fold_id", "date", "store_nbr", "family", "y_true", "y_pred", "horizon_day"]
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame["model_name"] = "lightgbm_G5"
    frame["y_pred"] = frame["y_pred"].astype(float)
    frame["y_true"] = frame["y_true"].astype(float)
    frame["y_pred_clipped"] = frame["y_pred"].clip(lower=0)
    return frame[PRED_COLUMNS]


# --- 1. zero_recent_sales --------------------------------------------------

TRAIN_END = pd.Timestamp("2017-01-10")
N_DAYS = 3  # window (Jan 7, Jan 10] = Jan 8, 9, 10


def _zero_rule_sales() -> pd.DataFrame:
    """Five series around TRAIN_END, each testing one clause of contract 1."""

    dates = pd.date_range("2017-01-01", "2017-01-15", freq="D")
    rows = []
    for date in dates:
        in_window = TRAIN_END - pd.Timedelta(days=N_DAYS) < date <= TRAIN_END
        after = date > TRAIN_END
        # A: sales before, all zero in the window, sales again after -> zeroed.
        rows.append((date, 1, "A", 0.0 if in_window else 10.0))
        # B: one sale inside the window (on the cutoff day) -> kept.
        rows.append((date, 1, "B", 5.0 if date == TRAIN_END else 0.0))
        # D: zero in window, zero after too -> zeroed.
        rows.append((date, 2, "D", 0.0 if (in_window or after) else 3.0))
        # E: sales in window, zero after -> kept (rows after train_end are not read).
        rows.append((date, 2, "E", 0.0 if after else 4.0))
    # C: no row inside the window at all (last row Jan 5) -> never zeroed.
    for date in pd.date_range("2017-01-01", "2017-01-05", freq="D"):
        rows.append((date, 3, "C", 0.0))
    return pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales"])


def _zero_rule_predictions() -> pd.DataFrame:
    rows = []
    for store, family in [(1, "A"), (1, "B"), (2, "D"), (2, "E"), (3, "C")]:
        rows.append((1, "2017-01-11", store, family, 1.0, 2.5, 1))
        rows.append((1, "2017-01-12", store, family, 1.0, -0.5, 2))
    return _pred_rows(rows)


def _by_series(frame: pd.DataFrame) -> dict:
    return {
        (int(r.store_nbr), r.family, pd.Timestamp(r.date)): (r.y_pred, r.y_pred_clipped)
        for r in frame.itertuples()
    }


# Contract 1: zeroed series -> y_pred and y_pred_clipped exactly 0.0; others unchanged
def test_zero_recent_sales_zeroes_only_all_zero_recent_series():
    from favorita.models.postprocess import zero_recent_sales

    predictions = _zero_rule_predictions()
    out = zero_recent_sales(predictions, _zero_rule_sales(), TRAIN_END, N_DAYS)

    assert len(out) == len(predictions)
    before, after = _by_series(predictions), _by_series(out)
    zeroed = {(1, "A"), (2, "D")}
    for (store, family, date), (y_pred, y_clipped) in after.items():
        if (store, family) in zeroed:
            assert y_pred == 0.0 and y_clipped == 0.0, (store, family, date)
        else:
            assert (y_pred, y_clipped) == before[(store, family, date)], (store, family, date)


# Contract 1: a series with no row in (train_end - n_days, train_end] is never zeroed
def test_zero_recent_sales_skips_series_without_rows_in_window():
    from favorita.models.postprocess import zero_recent_sales

    predictions = _zero_rule_predictions()
    out = zero_recent_sales(predictions, _zero_rule_sales(), TRAIN_END, N_DAYS)
    c_rows = out[(out["store_nbr"] == 3) & (out["family"] == "C")]
    assert list(c_rows["y_pred"]) == [2.5, -0.5]
    assert list(c_rows["y_pred_clipped"]) == [2.5, 0.0]


# Contract 1: only sales rows with date <= train_end are read
def test_zero_recent_sales_ignores_sales_after_train_end():
    from favorita.models.postprocess import zero_recent_sales

    sales = _zero_rule_sales()
    perturbed = sales.copy()
    after = perturbed["date"] > TRAIN_END
    perturbed.loc[after, "sales"] = perturbed.loc[after, "sales"] * 10 + 7

    predictions = _zero_rule_predictions()
    left = zero_recent_sales(predictions, sales, TRAIN_END, N_DAYS)
    right = zero_recent_sales(predictions, perturbed, TRAIN_END, N_DAYS)
    pd.testing.assert_frame_equal(
        left.sort_values(KEY).reset_index(drop=True),
        right.sort_values(KEY).reset_index(drop=True),
    )


# Contract 1: returns a copy; model_name replaces the column when given
def test_zero_recent_sales_returns_copy_and_renames():
    from favorita.models.postprocess import zero_recent_sales

    predictions = _zero_rule_predictions()
    snapshot = predictions.copy(deep=True)

    out = zero_recent_sales(predictions, _zero_rule_sales(), TRAIN_END, N_DAYS)
    pd.testing.assert_frame_equal(predictions, snapshot)
    assert set(out["model_name"]) == {"lightgbm_G5"}

    renamed = zero_recent_sales(
        predictions, _zero_rule_sales(), TRAIN_END, N_DAYS, model_name="lightgbm_G5_zero3"
    )
    assert set(renamed["model_name"]) == {"lightgbm_G5_zero3"}
    pd.testing.assert_frame_equal(predictions, snapshot)


# Contract 1: n_days < 1 raises ValueError
@pytest.mark.parametrize("n_days", [0, -1])
def test_zero_recent_sales_rejects_non_positive_window(n_days):
    from favorita.models.postprocess import zero_recent_sales

    with pytest.raises(ValueError):
        zero_recent_sales(_zero_rule_predictions(), _zero_rule_sales(), TRAIN_END, n_days)


# --- 2. choose_zero_window -------------------------------------------------

SELECT_HORIZON = 5
SELECT_DATES = pd.date_range("2017-01-01", "2017-03-01", freq="D")


def _selection_case(fold5_true: float = 100.0):
    """Five folds; series k (store k) is predicted only in fold k.

    Series k sells 10 per day, except 0 in the 3 days up to fold k's
    train_end, so window 3 zeroes it and windows >= 4 do not. Folds 1-4 have
    y_true 0 and y_pred 0.5 (zeroing helps); fold 5 has y_true = y_pred =
    ``fold5_true`` (zeroing hurts).

    Window 3:  folds 1-4 RMSLE 0, fold 5 log1p(100) = 4.615 -> 5-fold mean 0.923
    Window 10: folds 1-4 RMSLE log1p(0.5) = 0.405, fold 5 0 -> 5-fold mean 0.324
    """

    base = pd.DataFrame({"date": SELECT_DATES})
    folds = build_validation_folds(base, n_folds=5, horizon_days=SELECT_HORIZON)

    sales_rows, pred_rows = [], []
    for fold in folds.itertuples():
        k = int(fold.fold_id)
        future = fold5_true if k == 5 else 0.0
        for date in SELECT_DATES:
            if date <= fold.train_end - pd.Timedelta(days=3):
                value = 10.0
            elif date <= fold.train_end:
                value = 0.0
            else:
                value = future
            sales_rows.append((date, k, "X", value))
        for h in range(1, SELECT_HORIZON + 1):
            date = fold.train_end + pd.Timedelta(days=h)
            y_pred = fold5_true if k == 5 else 0.5
            pred_rows.append((k, date, k, "X", future, y_pred, h))

    sales = pd.DataFrame(sales_rows, columns=["date", "store_nbr", "family", "sales"])
    return _pred_rows(pred_rows), sales, folds


# Contract 2: choice uses selection_folds (1-4) only; hand case -> window 3
def test_choose_zero_window_uses_selection_folds_only():
    from favorita.models.postprocess import choose_zero_window

    predictions, sales, folds = _selection_case()
    assert choose_zero_window(predictions, sales, folds, candidates=(3, 10)) == 3
    # With fold 5 in the selection the answer flips (5-fold means 0.923 vs 0.324).
    assert (
        choose_zero_window(
            predictions, sales, folds, candidates=(3, 10), selection_folds=(1, 2, 3, 4, 5)
        )
        == 10
    )


# Contract 2: folds outside the selection never change the answer
def test_choose_zero_window_ignores_non_selection_folds():
    from favorita.models.postprocess import choose_zero_window

    answers = set()
    for fold5_true in (0.0, 100.0, 5000.0):
        predictions, sales, folds = _selection_case(fold5_true)
        answers.add(choose_zero_window(predictions, sales, folds, candidates=(3, 10)))
    assert answers == {3}


# Contract 2: ties -> the smaller window (windows 10 and 20 zero nothing here)
def test_choose_zero_window_tie_picks_smaller_window():
    from favorita.models.postprocess import choose_zero_window

    predictions, sales, folds = _selection_case()
    assert choose_zero_window(predictions, sales, folds, candidates=(20, 10)) == 10


# --- 3. log_average --------------------------------------------------------


def _pair():
    rows_a = [
        (1, "2017-01-11", 1, "A", 2.0, 0.0, 1),
        (1, "2017-01-11", 1, "B", 4.0, 3.0, 1),
        (1, "2017-01-12", 1, "A", 1.0, -2.0, 2),  # clipped to 0
    ]
    rows_b = [
        (1, "2017-01-12", 1, "A", 1.0, 3.0, 2),
        (1, "2017-01-11", 1, "A", 2.0, 3.0, 1),
        (1, "2017-01-11", 1, "B", 4.0, 3.0, 1),
    ]
    a, b = _pred_rows(rows_a), _pred_rows(rows_b)
    b["model_name"] = "ridge_G5"
    return a, b


# Contract 3: y_pred = y_pred_clipped = expm1(w*log1p(a) + (1-w)*log1p(b)) on clipped inputs;
# hand case a=0, b=3, w=0.5 -> expm1(log1p(3)/2) = expm1(log 2) = 1.0
def test_log_average_hand_case_and_alignment_by_key():
    from favorita.models.postprocess import log_average

    a, b = _pair()
    out = log_average(a, b)

    assert len(out) == 3
    assert set(out["model_name"]) == {"ensemble"}
    by_key = out.set_index(["store_nbr", "family", "date"])
    jan11, jan12 = pd.Timestamp("2017-01-11"), pd.Timestamp("2017-01-12")
    assert by_key.loc[(1, "A", jan11), "y_pred"] == pytest.approx(1.0)
    assert by_key.loc[(1, "A", jan11), "y_pred_clipped"] == pytest.approx(1.0)
    assert by_key.loc[(1, "B", jan11), "y_pred"] == pytest.approx(3.0)
    # a's -2.0 is clipped to 0 before averaging -> same as the hand case
    assert by_key.loc[(1, "A", jan12), "y_pred"] == pytest.approx(1.0)
    assert by_key.loc[(1, "A", jan12), "y_pred_clipped"] == pytest.approx(1.0)

    # y_true and horizon_day are kept
    assert by_key.loc[(1, "A", jan11), "y_true"] == 2.0
    assert by_key.loc[(1, "A", jan12), "y_true"] == 1.0
    assert int(by_key.loc[(1, "A", jan12), "horizon_day"]) == 2
    assert int(by_key.loc[(1, "B", jan11), "horizon_day"]) == 1


# Contract 3: weight and model_name arguments
def test_log_average_weight_and_name():
    from favorita.models.postprocess import log_average

    a, b = _pair()
    only_a = log_average(a, b, weight=1.0, model_name="blend").set_index(["store_nbr", "family", "date"])
    assert set(only_a["model_name"]) == {"blend"}
    expected = a.set_index(["store_nbr", "family", "date"])["y_pred_clipped"]
    for key, value in expected.items():
        assert only_a.loc[key, "y_pred"] == pytest.approx(value)

    w = 0.25
    mixed = log_average(a, b, weight=w).set_index(["store_nbr", "family", "date"])
    key = (1, "A", pd.Timestamp("2017-01-11"))
    assert mixed.loc[key, "y_pred"] == pytest.approx(np.expm1(w * np.log1p(0.0) + (1 - w) * np.log1p(3.0)))


# Contract 3: ValueError on differing key sets, duplicated keys, y_true mismatch, bad weight
def test_log_average_rejects_misaligned_inputs():
    from favorita.models.postprocess import log_average

    a, b = _pair()

    with pytest.raises(ValueError):
        log_average(a, b.iloc[:2])  # key sets differ

    duplicated = pd.concat([b, b.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        log_average(a, duplicated)
    with pytest.raises(ValueError):
        log_average(duplicated, a)

    wrong_truth = b.copy()
    wrong_truth.loc[0, "y_true"] = 999.0
    with pytest.raises(ValueError):
        log_average(a, wrong_truth)

    for weight in (-0.1, 1.5):
        with pytest.raises(ValueError):
            log_average(a, b, weight=weight)


# --- 4. choose_ensemble_weight (Phase 2-3 contract item 9) -------------------

LOG_TRUE = np.log1p(10.0)


def _weight_case(fold5_shift_a: float = 0.5, fold5_shift_b: float = -0.5):
    """y_true = 10 everywhere; a and b are shifted in log1p space.

    Folds 1-4: a = +0.3, b = -0.7 -> blend error w - 0.7 -> best w = 0.7.
    Fold 5: shifts given (default +0.5 / -0.5 -> best w = 0.5).
    """

    rows_a, rows_b = [], []
    for fold_id in range(1, 6):
        shift_a, shift_b = (fold5_shift_a, fold5_shift_b) if fold_id == 5 else (0.3, -0.7)
        for day in range(1, 4):
            date = pd.Timestamp("2017-01-01") + pd.Timedelta(days=10 * fold_id + day)
            for store in (1, 2):
                rows_a.append((fold_id, date, store, "X", 10.0, float(np.expm1(LOG_TRUE + shift_a)), day))
                rows_b.append((fold_id, date, store, "X", 10.0, float(np.expm1(LOG_TRUE + shift_b)), day))
    a, b = _pred_rows(rows_a), _pred_rows(rows_b)
    b["model_name"] = "ridge_G5"
    return a, b


# Contract 9: grid search on the selection folds (default 1-4, grid 0..1 step 0.1)
def test_choose_ensemble_weight_hand_case():
    from favorita.models.postprocess import choose_ensemble_weight

    a, b = _weight_case()
    assert choose_ensemble_weight(a, b) == pytest.approx(0.7)
    assert choose_ensemble_weight(a, b, selection_folds=(1, 2, 3, 4)) == pytest.approx(0.7)
    # Fold 5 alone favours a different weight.
    assert choose_ensemble_weight(a, b, selection_folds=(5,)) == pytest.approx(0.5)


# Contract 9: non-selection folds never change the answer
def test_choose_ensemble_weight_ignores_non_selection_folds():
    from favorita.models.postprocess import choose_ensemble_weight

    answers = set()
    for shift_a, shift_b in [(0.5, -0.5), (3.0, 2.0), (-2.0, -3.0), (0.0, 5.0)]:
        a, b = _weight_case(shift_a, shift_b)
        answers.add(round(float(choose_ensemble_weight(a, b, selection_folds=(1, 2, 3, 4))), 6))
    assert answers == {0.7}


# Contract 9: the grid is a parameter; the chosen weight is one of its values
def test_choose_ensemble_weight_custom_grid():
    from favorita.models.postprocess import choose_ensemble_weight

    a, b = _weight_case()
    assert choose_ensemble_weight(a, b, candidates=(0.0, 0.25, 0.5, 0.75, 1.0)) == pytest.approx(0.75)
    assert choose_ensemble_weight(a, b, candidates=(0.0, 1.0)) == pytest.approx(1.0)
