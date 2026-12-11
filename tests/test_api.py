"""Local forecast API (SPEC R9): serves the batch forecast file written by `favorita predict`."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from favorita.api import create_app

CUTOFF = pd.Timestamp("2017-08-15")
from favorita.config import HORIZON


@pytest.fixture
def forecast_dir(tmp_path):
    dates = pd.date_range(CUTOFF + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    rows = [
        {"date": date, "store_nbr": store, "family": family, "sales": float(i)}
        for store in (1, 2)
        for family in ("DAIRY", "BREAD/BAKERY")
        for i, date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "forecast.parquet", index=False)
    metadata = {
        "model_name": "lightgbm",
        "package_version": "0.1.0",
        "cutoff": "2017-08-15",
        "validation_rmsle": 0.4,
        "baseline_name": "log_weekday_profile",
        "baseline_rmsle": 0.5,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return tmp_path


@pytest.fixture
def client(forecast_dir):
    return TestClient(create_app(forecast_dir))


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metadata_returns_model_and_validation_score(client):
    body = client.get("/metadata").json()
    assert body["cutoff"] == "2017-08-15"
    assert body["validation_rmsle"] == 0.4
    assert body["baseline_name"] == "log_weekday_profile"


def test_forecast_returns_horizon_dated_values_in_order(client):
    response = client.get("/forecast", params={"store_nbr": 1, "family": "DAIRY"})
    assert response.status_code == 200
    body = response.json()
    assert body["store_nbr"] == 1
    assert body["family"] == "DAIRY"
    assert body["cutoff"] == "2017-08-15"
    dates = [point["date"] for point in body["forecasts"]]
    assert len(dates) == HORIZON
    assert dates[0] == "2017-08-16"
    assert dates[-1] == "2017-08-31"
    assert [point["sales"] for point in body["forecasts"]] == [float(i) for i in range(HORIZON)]


def test_family_with_slash_and_lower_case_is_found(client):
    response = client.get("/forecast", params={"store_nbr": 2, "family": "bread/bakery"})
    assert response.status_code == 200
    assert response.json()["family"] == "BREAD/BAKERY"


@pytest.mark.parametrize(
    "params",
    [{"store_nbr": 99, "family": "DAIRY"}, {"store_nbr": 1, "family": "NOT A FAMILY"}],
)
def test_unknown_store_or_family_returns_404(client, params):
    assert client.get("/forecast", params=params).status_code == 404


@pytest.mark.parametrize(
    "params",
    [{"store_nbr": "abc", "family": "DAIRY"}, {"store_nbr": 0, "family": "DAIRY"}, {"family": "DAIRY"}, {"store_nbr": 1}],
)
def test_invalid_input_returns_422(client, params):
    assert client.get("/forecast", params=params).status_code == 422


def test_missing_forecast_file_returns_503_not_a_crash(tmp_path):
    client = TestClient(create_app(tmp_path))
    assert client.get("/health").status_code == 200
    assert client.get("/forecast", params={"store_nbr": 1, "family": "DAIRY"}).status_code == 503
    assert client.get("/metadata").status_code == 503
