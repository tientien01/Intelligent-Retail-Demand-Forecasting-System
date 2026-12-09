"""MLflow adapter used by model selection and hyperparameter tuning."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping

import mlflow


@dataclass(frozen=True)
class MlflowRun:
    """Small stable handle passed to tracking helpers."""

    run_id: str
    run_name: str


def _serialize(value: Any) -> str | int | float | bool:
    """Convert a parameter to a value accepted by MLflow."""

    if value is None:
        return "None"
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)


class MlflowTracker:
    """Required MLflow backend for reproducible experiments.

    The tracker intentionally has no local fallback. If MLflow cannot create
    a run, the experiment fails instead of producing an untracked result.
    """

    def __init__(self, tracking_uri: str, experiment_name: str):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    @contextmanager
    def start_run(
        self,
        *,
        run_name: str,
        tags: Mapping[str, Any] | None = None,
        nested: bool = False,
    ) -> Iterator[MlflowRun]:
        """Create and close one MLflow run, marking failures explicitly."""

        active_run = mlflow.start_run(
            run_name=run_name,
            nested=nested,
            tags={str(k): str(v) for k, v in (tags or {}).items()},
        )
        run = MlflowRun(run_id=active_run.info.run_id, run_name=run_name)

        try:
            yield run
        except Exception as exc:
            mlflow.set_tag("run_status", "FAILED")
            mlflow.log_text(str(exc), "error.txt")
            mlflow.end_run(status="FAILED")
            raise
        else:
            mlflow.set_tag("run_status", "COMPLETED")
            mlflow.end_run(status="FINISHED")

    def log_params(
        self,
        params: Mapping[str, Any],
        *,
        run: MlflowRun | None = None,
    ) -> None:
        values = {str(key): _serialize(value) for key, value in params.items()}
        mlflow.log_params(values, run_id=run.run_id if run else None)

    def log_metrics(
        self,
        metrics: Mapping[str, Any],
        *,
        run: MlflowRun | None = None,
        step: int | None = None,
    ) -> None:
        clean_metrics: dict[str, float] = {}
        for name, value in metrics.items():
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"Metric '{name}' must be finite; received {value!r}."
                )
            clean_metrics[str(name)] = numeric_value
        mlflow.log_metrics(
            clean_metrics,
            step=step,
            run_id=run.run_id if run else None,
        )

    def log_config(
        self,
        config: Mapping[str, Any],
        *,
        run: MlflowRun | None = None,
    ) -> None:
        mlflow.log_dict(
            dict(config),
            artifact_file="config/config_snapshot.json",
            run_id=run.run_id if run else None,
        )

    def log_artifacts(
        self,
        artifacts: Mapping[str, str | Path],
        *,
        run: MlflowRun | None = None,
    ) -> None:
        for artifact_name, source_path in artifacts.items():
            source = Path(source_path)
            if not source.is_file():
                raise FileNotFoundError(f"Artifact not found: {source}")

            target = Path(artifact_name)
            if target.is_absolute() or ".." in target.parts:
                raise ValueError("Artifact names must be relative paths.")

            mlflow.log_artifact(
                str(source),
                artifact_path=None if str(target.parent) == "." else str(target.parent),
                run_id=run.run_id if run else None,
            )
