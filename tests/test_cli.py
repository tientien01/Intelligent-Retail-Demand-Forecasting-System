"""`favorita train` -> `favorita predict` -> API, end to end on synthetic Kaggle-shaped CSVs (SPEC R9)."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from conftest import N_DAYS, START, make_synthetic_data
from favorita.api import create_app
from favorita.cli import main

from favorita.config import HORIZON
CUTOFF = pd.Timestamp(START) + pd.Timedelta(days=N_DAYS - HORIZON - 1)
SMALL = ["--n-cutoffs", "4", "--n-estimators", "5"]


@pytest.fixture
def data_dir(tmp_path):
    synthetic = make_synthetic_data()
    raw = tmp_path / "raw"
    raw.mkdir()
    sales = synthetic.sales
    train = sales.loc[sales["date"] <= CUTOFF].reset_index(drop=True)
    train.insert(0, "id", range(len(train)))
    train.to_csv(raw / "train.csv", index=False)
    test = sales.loc[sales["date"] > CUTOFF, ["date", "store_nbr", "family", "onpromotion"]]
    test.insert(0, "id", range(len(test)))
    test.to_csv(raw / "test.csv", index=False)
    synthetic.stores.to_csv(raw / "stores.csv", index=False)
    synthetic.holidays.to_csv(raw / "holidays_events.csv", index=False)
    synthetic.oil.to_csv(raw / "oil.csv", index=False)
    synthetic.transactions.to_csv(raw / "transactions.csv", index=False)
    return raw


def test_train_predict_then_serve(data_dir, tmp_path):
    models, forecasts = tmp_path / "models", tmp_path / "forecasts"
    assert main(["train", "--data-dir", str(data_dir), "--model-dir", str(models), *SMALL]) == 0
    assert (models / "model.joblib").is_file()

    cutoff = CUTOFF.strftime("%Y-%m-%d")
    args = ["predict", "--cutoff", cutoff, "--data-dir", str(data_dir), "--model-dir", str(models)]
    assert main([*args, "--out-dir", str(forecasts)]) == 0
    written = pd.read_parquet(forecasts / "forecast.parquet")
    assert len(written) == 4 * HORIZON
    metadata = json.loads((forecasts / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["cutoff"] == cutoff
    assert "schema" not in metadata

    client = TestClient(create_app(forecasts))
    body = client.get("/forecast", params={"store_nbr": 1, "family": "PRODUCE"}).json()
    assert len(body["forecasts"]) == HORIZON
    assert body["cutoff"] == cutoff


def test_predict_with_another_cutoff_fails_with_a_message(data_dir, tmp_path, capsys):
    models = tmp_path / "models"
    main(["train", "--data-dir", str(data_dir), "--model-dir", str(models), *SMALL])
    code = main(["predict", "--cutoff", "2017-01-01", "--data-dir", str(data_dir), "--model-dir", str(models),
                 "--out-dir", str(tmp_path / "forecasts")])
    assert code == 1
    assert "cutoff" in capsys.readouterr().err


def test_predict_without_a_trained_model_fails_with_a_message(data_dir, tmp_path, capsys):
    code = main(["predict", "--data-dir", str(data_dir), "--model-dir", str(tmp_path / "none"),
                 "--out-dir", str(tmp_path / "forecasts")])
    assert code == 1
    assert "favorita train" in capsys.readouterr().err
