"""Local forecast API: serves the batch forecast written by ``favorita predict``.

Inference is batch, not on the fly: the API only reads ``forecast.parquet``
and ``metadata.json`` from one folder, so it needs neither the raw data nor
the feature pipeline at request time. Forecasts change only when ``predict``
is re-run (then restart the server).

Run locally: ``uv run uvicorn favorita.api:app``. The folder defaults to
``artifacts/forecasts/`` and can be overridden with ``FAVORITA_FORECAST_DIR``.
"""

import json
import os
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from .config import FORECASTS_DIR

FORECAST_FILE = "forecast.parquet"
METADATA_FILE = "metadata.json"


class ForecastStore:
    """Loads the forecast folder on first use and indexes it by (store_nbr, family)."""

    def __init__(self, forecast_dir: Path):
        self.forecast_dir = Path(forecast_dir)
        self._series: dict[tuple[int, str], list[dict]] | None = None
        self._metadata: dict | None = None

    def _load(self) -> None:
        forecast_path = self.forecast_dir / FORECAST_FILE
        metadata_path = self.forecast_dir / METADATA_FILE
        if not forecast_path.is_file() or not metadata_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="No forecast available: run `favorita train` and `favorita predict` first.",
            )
        frame = pd.read_parquet(forecast_path).sort_values(["store_nbr", "family", "date"])
        series = {}
        for (store, family), group in frame.groupby(["store_nbr", "family"], sort=False):
            series[(int(store), str(family))] = [
                {"date": date.strftime("%Y-%m-%d"), "sales": float(sales)}
                for date, sales in zip(pd.to_datetime(group["date"]), group["sales"])
            ]
        self._metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self._series = series

    @property
    def metadata(self) -> dict:
        if self._metadata is None:
            self._load()
        return self._metadata

    def forecast(self, store_nbr: int, family: str) -> tuple[str, list[dict]]:
        if self._series is None:
            self._load()
        key = (store_nbr, family.strip().upper())
        if key not in self._series:
            stores = {store for store, _ in self._series}
            missing = "store_nbr" if store_nbr not in stores else "family"
            raise HTTPException(status_code=404, detail=f"Unknown {missing}.")
        return key[1], self._series[key]


def create_app(forecast_dir: Path) -> FastAPI:
    store = ForecastStore(forecast_dir)
    app = FastAPI(
        title="Favorita demand forecast",
        description="16-day sales forecasts per store and product family, computed in batch.",
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/metadata")
    def metadata() -> dict:
        return store.metadata

    @app.get("/forecast")
    def forecast(
        store_nbr: Annotated[int, Query(ge=1, description="Store number, e.g. 1")],
        family: Annotated[str, Query(min_length=1, max_length=64, description="Product family, e.g. DAIRY")],
    ) -> dict:
        family_name, points = store.forecast(store_nbr, family)
        return {
            "store_nbr": store_nbr,
            "family": family_name,
            "cutoff": store.metadata.get("cutoff"),
            "forecasts": points,
        }

    return app


app = create_app(Path(os.environ.get("FAVORITA_FORECAST_DIR", FORECASTS_DIR)))
