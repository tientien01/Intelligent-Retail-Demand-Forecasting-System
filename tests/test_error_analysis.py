"""Contracts for the R5 error-analysis helpers (favorita.evaluation.error_analysis)."""

import numpy as np
import pandas as pd
import pytest

from favorita.evaluation.error_analysis import (
    add_day_flags,
    add_promo_flag,
    add_volume_bucket,
    between_group_share,
    business_metrics,
    compare_models,
    error_table,
    fold_summary,
    rmsle_by,
    worst_series,
)
from favorita.evaluation.metrics import calculate_rmsle


def _pred(rows):
    frame = pd.DataFrame(
        rows, columns=["fold_id", "date", "store_nbr", "family", "y_true", "y_pred_clipped"]
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame["y_pred"] = frame["y_pred_clipped"]
    frame["horizon_day"] = 1
    return frame


@pytest.fixture
def pred():
    return _pred(
        [
            (1, "2017-08-01", 1, "A", 10.0, 10.0),
            (1, "2017-08-01", 1, "B", 0.0, 5.0),
            (1, "2017-08-02", 2, "A", 100.0, 50.0),
            (1, "2017-08-02", 2, "B", 3.0, 3.0),
        ]
    )


# --- rmsle_by ---------------------------------------------------------------


def test_rmsle_by_matches_metric_per_group(pred):
    table = rmsle_by(pred, "family").set_index("family")
    for family, group in pred.groupby("family"):
        expected = calculate_rmsle(group["y_true"], group["y_pred_clipped"])
        assert table.loc[family, "rmsle"] == pytest.approx(expected)
        assert table.loc[family, "n_rows"] == len(group)


def test_rmsle_by_share_sums_to_one_and_sorted(pred):
    table = rmsle_by(pred, ["store_nbr"])
    assert table["sq_err_share"].sum() == pytest.approx(1.0)
    assert table["rmsle"].is_monotonic_decreasing


def test_rmsle_by_bias_is_relative_volume_error(pred):
    table = rmsle_by(pred, "family").set_index("family")
    # family A: actual 110, predicted 60.
    assert table.loc["A", "actual_sum"] == pytest.approx(110.0)
    assert table.loc["A", "pred_sum"] == pytest.approx(60.0)
    assert table.loc["A", "bias"] == pytest.approx(60.0 / 110.0 - 1.0)


def test_rmsle_by_bias_is_nan_when_no_actual_sales():
    frame = _pred([(1, "2017-08-01", 1, "A", 0.0, 2.0)])
    assert np.isnan(rmsle_by(frame, "family")["bias"].iloc[0])


@pytest.mark.parametrize("by", [[], "missing_col"])
def test_rmsle_by_rejects_bad_group(pred, by):
    with pytest.raises((ValueError, KeyError)):
        rmsle_by(pred, by)


# --- add_day_flags ------------------------------------------------------------


@pytest.fixture
def stores():
    return pd.DataFrame(
        {
            "store_nbr": [1, 2],
            "city": ["Quito", "Guayaquil"],
            "state": ["Pichincha", "Guayas"],
            "type": ["A", "B"],
            "cluster": [1, 2],
        }
    )


def _holidays(rows):
    return pd.DataFrame(
        rows, columns=["date", "type", "locale", "locale_name", "description", "transferred"]
    ).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_day_flags_local_holiday_only_hits_its_city(stores):
    frame = _pred(
        [
            (1, "2017-08-10", 1, "A", 1.0, 1.0),
            (1, "2017-08-10", 2, "A", 1.0, 1.0),
        ]
    )
    holidays = _holidays([("2017-08-10", "Holiday", "Local", "Quito", "x", False)])
    out = add_day_flags(frame, holidays, stores)
    assert out["is_holiday"].tolist() == [1, 0]
    assert out["day_type"].tolist() == ["holiday", "normal"]


def test_day_flags_payday_and_priority(stores):
    frame = _pred(
        [
            (1, "2017-07-31", 1, "A", 1.0, 1.0),  # month end -> payday
            (1, "2017-08-15", 1, "A", 1.0, 1.0),  # 15th and a national holiday
            (1, "2017-08-03", 1, "A", 1.0, 1.0),  # event
            (1, "2017-08-04", 1, "A", 1.0, 1.0),  # normal
        ]
    )
    holidays = _holidays(
        [
            ("2017-08-15", "Holiday", "National", "Ecuador", "x", False),
            ("2017-08-03", "Event", "National", "Ecuador", "y", False),
        ]
    )
    out = add_day_flags(frame, holidays, stores)
    assert out["is_payday"].tolist() == [1, 1, 0, 0]
    assert out["day_type"].tolist() == ["payday", "holiday", "event", "normal"]


def test_day_flags_ignore_transferred_holiday(stores):
    frame = _pred([(1, "2017-08-10", 1, "A", 1.0, 1.0)])
    holidays = _holidays([("2017-08-10", "Holiday", "National", "Ecuador", "x", True)])
    assert add_day_flags(frame, holidays, stores)["is_holiday"].tolist() == [0]


def test_day_flags_keep_rows_and_order(pred, stores):
    holidays = _holidays([("2017-08-01", "Holiday", "National", "Ecuador", "x", False)])
    out = add_day_flags(pred, holidays, stores)
    assert len(out) == len(pred)
    pd.testing.assert_frame_equal(out[pred.columns], pred)


# --- add_volume_bucket ----------------------------------------------------------


@pytest.fixture
def history():
    dates = pd.date_range("2017-07-01", "2017-08-10", freq="D")
    level = {("A", 1): 0.0, ("A", 2): 0.5, ("B", 1): 5.0, ("B", 2): 2000.0}
    rows = [
        (d, store, family, value)
        for d in dates
        for (family, store), value in level.items()
    ]
    return pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales"])


@pytest.fixture
def folds():
    return pd.DataFrame(
        {
            "fold_id": [1],
            "train_start": [pd.Timestamp("2017-07-01")],
            "train_end": [pd.Timestamp("2017-07-31")],
            "valid_start": [pd.Timestamp("2017-08-01")],
            "valid_end": [pd.Timestamp("2017-08-15")],
        }
    )


def test_volume_bucket_fixed_edges(pred, history, folds):
    out = add_volume_bucket(pred, history, folds).set_index(["store_nbr", "family"])
    assert out.loc[(1, "A"), "volume_bucket"] == "zero"
    assert out.loc[(1, "B"), "volume_bucket"] == "1-10"
    assert out.loc[(2, "A"), "volume_bucket"] == "<1"
    assert out.loc[(2, "B"), "volume_bucket"] == ">=1000"
    assert out.loc[(2, "B"), "pre_cutoff_mean"] == pytest.approx(2000.0)


def test_volume_bucket_ignores_sales_after_cutoff(pred, history, folds):
    before = add_volume_bucket(pred, history, folds)
    changed = history.copy()
    changed.loc[changed["date"] > "2017-07-31", "sales"] = 1e6
    after = add_volume_bucket(pred, changed, folds)
    pd.testing.assert_frame_equal(before, after)


def test_volume_bucket_series_without_history_is_unknown(history, folds):
    frame = _pred([(1, "2017-08-01", 9, "A", 1.0, 1.0)])
    assert add_volume_bucket(frame, history, folds)["volume_bucket"].tolist() == ["no history"]


def test_volume_bucket_keeps_rows_and_order(pred, history, folds):
    out = add_volume_bucket(pred, history, folds)
    pd.testing.assert_frame_equal(out[pred.columns], pred)


# --- compare_models -----------------------------------------------------------


def test_compare_models_delta(pred):
    baseline = pred.assign(y_pred_clipped=pred["y_true"] + 1.0)
    table = compare_models(pred, baseline, "family", names=("model", "base")).set_index("family")
    for family, group in pred.groupby("family"):
        m = calculate_rmsle(group["y_true"], group["y_pred_clipped"])
        b = calculate_rmsle(group["y_true"], group["y_true"] + 1.0)
        assert table.loc[family, "rmsle_model"] == pytest.approx(m)
        assert table.loc[family, "rmsle_base"] == pytest.approx(b)
        assert table.loc[family, "delta"] == pytest.approx(m - b)


def test_compare_models_rejects_mismatched_keys(pred):
    with pytest.raises(ValueError):
        compare_models(pred, pred.iloc[:-1], "family")


# --- add_promo_flag -------------------------------------------------------------


def test_promo_flag_matches_target_day_and_fills_missing(pred):
    train = pd.DataFrame({
        "date": pd.to_datetime(["2017-08-01", "2017-08-01", "2017-08-02"]),
        "store_nbr": [1, 1, 2],
        "family": ["A", "B", "A"],
        "sales": [0.0, 0.0, 0.0],
        "onpromotion": [3.0, 0.0, 1.0],
    })
    out = add_promo_flag(pred, train)
    assert out["onpromotion"].tolist() == [3.0, 0.0, 1.0, 0.0]  # (2, B) has no row -> 0
    assert out["on_promo"].tolist() == [True, False, True, False]
    pd.testing.assert_frame_equal(out[pred.columns], pred)


# --- error_table / fold_summary ---------------------------------------------------


def test_error_table_combines_both_models(pred):
    baseline = pred.assign(y_pred_clipped=pred["y_true"] + 1.0)
    table = error_table(pred, baseline, "family").set_index("family")
    assert table["row_share"].sum() == pytest.approx(1.0)
    assert table["sq_err_share"].sum() == pytest.approx(1.0)
    assert table.loc["A", "bias"] == pytest.approx(60.0 / 110.0 - 1.0)
    assert (table["delta"] == table["rmsle_model"] - table["rmsle_baseline"]).all()


def _two_folds(pred):
    second = pred.assign(fold_id=2, y_pred_clipped=pred["y_true"])  # perfect fold
    return pd.concat([pred, second], ignore_index=True)


def test_fold_summary_rows(pred):
    model = _two_folds(pred)
    baseline = model.assign(y_pred_clipped=model["y_true"] + 1.0)
    table = fold_summary(model, baseline, holdout_fold=2)
    fold1 = calculate_rmsle(pred["y_true"], pred["y_pred_clipped"])
    assert table.loc["fold 1", "rmsle_model"] == pytest.approx(fold1)
    assert table.loc["holdout fold", "rmsle_model"] == pytest.approx(0.0)
    assert table.loc["selection folds (mean)", "rmsle_model"] == pytest.approx(fold1)
    assert table.loc["all folds (mean)", "rmsle_model"] == pytest.approx(fold1 / 2)
    pooled = calculate_rmsle(model["y_true"], model["y_pred_clipped"])
    assert table.loc["pooled", "rmsle_model"] == pytest.approx(pooled)
    assert table.loc["fold 1", "relative_gain"] == pytest.approx(
        1 - table.loc["fold 1", "rmsle_model"] / table.loc["fold 1", "rmsle_baseline"]
    )


def test_fold_summary_rejects_unknown_holdout(pred):
    with pytest.raises(ValueError):
        fold_summary(pred, pred, holdout_fold=5)


# --- business_metrics -------------------------------------------------------------


def test_business_metrics_units(pred):
    row = business_metrics(pred).iloc[0]
    # errors: 0, +5, -50, 0 -> abs 55 over actual 113
    assert row["n_rows"] == 4
    assert row["mae"] == pytest.approx(55 / 4)
    assert row["wape"] == pytest.approx(55 / 113)
    assert row["bias"] == pytest.approx(68 / 113 - 1)
    assert row["under_units"] == pytest.approx(50.0)
    assert row["over_units"] == pytest.approx(5.0)


def test_business_metrics_by_group(pred):
    table = business_metrics(pred, "family").set_index("family")
    assert table.loc["B", "under_units"] == pytest.approx(0.0)
    assert table.loc["B", "over_units"] == pytest.approx(5.0)
    assert table.loc["A", "wape"] == pytest.approx(50 / 110)


# --- between_group_share ------------------------------------------------------------


def test_between_group_share_bounds():
    # Group A always exact, group B always off by the same amount -> all variance between groups.
    frame = _pred([
        (1, "2017-08-01", 1, "A", 1.0, 1.0),
        (1, "2017-08-02", 1, "A", 2.0, 2.0),
        (1, "2017-08-01", 1, "B", 0.0, np.e - 1),
        (1, "2017-08-02", 1, "B", 0.0, np.e - 1),
    ])
    assert between_group_share(frame, "family") == pytest.approx(1.0)
    assert between_group_share(frame, "date") == pytest.approx(0.0)


def test_between_group_share_zero_when_no_variation(pred):
    perfect = pred.assign(y_pred_clipped=pred["y_true"])
    assert between_group_share(perfect, "family") == 0.0


# --- worst_series -------------------------------------------------------------------


def test_worst_series_ranks_and_describes(pred):
    model = _two_folds(pred)
    table = worst_series(model, n=2)
    assert len(table) == 2
    assert table["rmsle"].is_monotonic_decreasing
    top = table.iloc[0]
    # (1, B): never sells; fold 1 predicts 5, fold 2 is exact.
    assert (top["store_nbr"], top["family"]) == (1, "B")
    assert top["worst_fold"] == 1
    assert top["actual_mean"] == pytest.approx(0.0)
    assert top["pred_mean"] == pytest.approx(2.5)
    assert top["zero_share"] == pytest.approx(1.0)
    assert np.isnan(top["bias"])
    second = table.iloc[1]
    # (2, A): fold 1 predicts 50 for 100.
    assert (second["store_nbr"], second["family"]) == (2, "A")
    assert second["pred_mean"] == pytest.approx(75.0)
