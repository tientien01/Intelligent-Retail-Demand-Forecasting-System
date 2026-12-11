"""Train/serve path of SPEC R9: `favorita train` and `favorita predict` share one feature pipeline."""

import numpy as np
import pandas as pd
import pytest

from favorita.features.presets import build_fold_dataset
from favorita.serving import (
    build_forecast_features,
    build_training_table,
    forecast,
    load_model,
    save_model,
    train_model,
)
from conftest import N_DAYS, START, make_synthetic_data

from favorita.config import HORIZON
CUTOFF = pd.Timestamp(START) + pd.Timedelta(days=N_DAYS - HORIZON - 1)
SMALL = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 1, "random_state": 0, "n_jobs": 1, "verbose": -1}


def _split():
    synthetic = make_synthetic_data()
    sales = synthetic.sales
    data = {
        "train": sales.loc[sales["date"] <= CUTOFF].reset_index(drop=True),
        "stores": synthetic.stores,
        "holidays": synthetic.holidays,
        "oil": synthetic.oil,
        "transactions": synthetic.transactions,
    }
    test = sales.loc[sales["date"] > CUTOFF, ["date", "store_nbr", "family", "onpromotion"]].reset_index(drop=True)
    return data, test


@pytest.fixture(scope="module")
def trained():
    data, test = _split()
    model, metadata = train_model(data, params=SMALL, n_cutoffs=4)
    return data, test, model, metadata


def test_forecast_features_match_training_columns_and_dtypes(trained):
    data, test, _, metadata = trained
    train_table, columns = build_training_table(data, CUTOFF, n_cutoffs=4)
    assert columns == metadata["features"]
    served = build_forecast_features(data, test, metadata)
    assert list(served[columns].columns) == columns
    for column in columns:
        assert served[column].dtype == train_table[column].dtype, column


def test_promotions_from_test_csv_reach_the_forecast_features(trained):
    data, test, _, metadata = trained
    served = build_forecast_features(data, test, metadata)
    merged = served.merge(test, on=["date", "store_nbr", "family"], suffixes=("", "_test"))
    assert len(merged) == len(served)
    assert merged["onpromotion"].sum() > 0
    np.testing.assert_allclose(merged["onpromotion"], merged["onpromotion_test"])


def test_forecast_has_horizon_non_negative_days_per_series(trained):
    data, test, model, metadata = trained
    result = forecast(model, metadata, data, test)
    assert list(result.columns) == ["date", "store_nbr", "family", "h", "sales"]
    counts = result.groupby(["store_nbr", "family"]).size()
    assert (counts == HORIZON).all() and len(counts) == 4
    assert result["date"].min() == CUTOFF + pd.Timedelta(days=1)
    assert result["date"].max() == CUTOFF + pd.Timedelta(days=HORIZON)
    assert result["sales"].notna().all() and (result["sales"] >= 0).all()


def test_series_without_history_gets_zero_forecast(trained):
    data, test, model, metadata = trained
    new_series = test.loc[(test["store_nbr"] == 1) & (test["family"] == "PRODUCE")].assign(family="BOOKS")
    result = forecast(model, metadata, data, pd.concat([test, new_series], ignore_index=True))
    books = result.loc[result["family"] == "BOOKS"]
    assert len(books) == HORIZON
    assert (books["sales"] == 0).all()


def test_metadata_records_cutoff_features_and_validation_score(trained):
    *_, metadata = trained
    assert metadata["cutoff"] == CUTOFF.strftime("%Y-%m-%d")
    assert metadata["horizon"] == HORIZON
    assert metadata["validation_rmsle"] < metadata["baseline_rmsle"]
    assert metadata["baseline_name"] == "log_weekday_profile"
    assert metadata["package_version"]


def test_cutoff_other_than_the_models_is_rejected(trained):
    data, test, model, metadata = trained
    with pytest.raises(ValueError, match="cutoff"):
        forecast(model, metadata, data, test, cutoff=CUTOFF - pd.Timedelta(days=1))


def test_saved_model_predicts_the_same(trained, tmp_path):
    data, test, model, metadata = trained
    save_model(model, metadata, tmp_path)
    loaded, loaded_metadata = load_model(tmp_path)
    assert loaded_metadata == metadata
    pd.testing.assert_frame_equal(
        forecast(model, metadata, data, test), forecast(loaded, loaded_metadata, data, test)
    )


def test_incomplete_forecast_window_is_rejected():
    data, test = _split()
    early = CUTOFF - pd.Timedelta(days=5)
    data = {**data, "train": data["train"].loc[data["train"]["date"] <= early]}
    model, metadata = train_model(data, params=SMALL, n_cutoffs=4)
    # test.csv starts 5 days after the model's cutoff: 5 of the HORIZON days have no rows.
    with pytest.raises(ValueError, match=f"{HORIZON} days"):
        forecast(model, metadata, data, test)


def test_forecast_features_equal_the_validation_features_for_the_same_cutoff(trained):
    """Serving builds exactly the rows the validation pipeline scores (values, not only columns)."""

    data, test, _, metadata = trained
    synthetic = make_synthetic_data()
    fold = {
        "train_end": CUTOFF,
        "valid_start": CUTOFF + pd.Timedelta(days=1),
        "valid_end": CUTOFF + pd.Timedelta(days=HORIZON),
    }
    _, valid, _ = build_fold_dataset(
        synthetic.sales, fold, design="direct", n_cutoffs=4, step_days=7, horizon=HORIZON,
        stores_df=synthetic.stores, holidays_df=synthetic.holidays, oil_df=synthetic.oil,
        transactions_df=synthetic.transactions,
    )
    served = build_forecast_features(data, test, metadata)
    columns = metadata["features"]
    order = ["store_nbr", "family", "date"]
    left = served.sort_values(order).reset_index(drop=True)[columns]
    right = valid.sort_values(order).reset_index(drop=True)[columns]
    pd.testing.assert_frame_equal(left, right, check_categorical=False)


def test_forecast_ignores_sales_after_the_cutoff(trained):
    data, test, model, metadata = trained
    leaked = make_synthetic_data().sales  # same frame, but with the HORIZON future days of sales
    expected = forecast(model, metadata, data, test)
    actual = forecast(model, metadata, {**data, "train": leaked}, test)
    pd.testing.assert_frame_equal(expected, actual)
