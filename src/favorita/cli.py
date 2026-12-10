"""Command line: ``favorita train`` and ``favorita predict`` (SPEC R9).

    uv run favorita train                          # fit on data/raw up to the last sales date
    uv run favorita predict --cutoff 2017-08-15    # 15-day forecast -> artifacts/forecasts/

``--n-cutoffs`` and ``--n-estimators`` shrink the model for a quick smoke run;
the defaults are the final R4 configuration.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from . import serving
from .config import FORECASTS_DIR, MODELS_DIR, RAW_DATA_DIR
from .api import FORECAST_FILE, METADATA_FILE

SERVED_METADATA_EXCLUDED = ("schema", "features", "params")


def _train(args) -> int:
    start = time.perf_counter()
    data = serving.load_raw(Path(args.data_dir))
    params = dict(serving.REFIT_PARAMS)
    if args.n_estimators is not None:
        params["n_estimators"] = args.n_estimators
    model, metadata = serving.train_model(data, args.cutoff, params=params, n_cutoffs=args.n_cutoffs)
    serving.save_model(model, metadata, Path(args.model_dir))
    print(
        f"Trained {metadata['model_name']} up to {metadata['cutoff']} on {metadata['n_training_rows']:,} rows "
        f"({len(metadata['features'])} features) in {time.perf_counter() - start:.0f} s -> {args.model_dir}"
    )
    return 0


def _predict(args) -> int:
    model, metadata = serving.load_model(Path(args.model_dir))
    data_dir = Path(args.data_dir)
    result = serving.forecast(model, metadata, serving.load_raw(data_dir), serving.load_test(data_dir), args.cutoff)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_dir / FORECAST_FILE, index=False)
    served = {key: value for key, value in metadata.items() if key not in SERVED_METADATA_EXCLUDED}
    served["forecast_rows"] = int(len(result))
    (out_dir / METADATA_FILE).write_text(json.dumps(served, indent=2), encoding="utf-8")
    n_series = result.groupby(["store_nbr", "family"]).ngroups
    print(
        f"Forecast {len(result):,} rows ({n_series:,} series, {result['date'].nunique()} days) "
        f"after {metadata['cutoff']} -> {out_dir / FORECAST_FILE}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="favorita", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="fit the final model and save it with its metadata")
    train.add_argument("--data-dir", default=str(RAW_DATA_DIR), help="folder with the Kaggle CSVs")
    train.add_argument("--model-dir", default=str(MODELS_DIR))
    train.add_argument("--cutoff", default=None, help="last training date (default: last sales date)")
    train.add_argument("--n-cutoffs", type=int, default=serving.N_CUTOFFS, help="weekly training cutoffs")
    train.add_argument("--n-estimators", type=int, default=None, help="override the number of trees")
    train.set_defaults(handler=_train)

    predict = commands.add_parser("predict", help="forecast the 15 days after the model's cutoff")
    predict.add_argument("--cutoff", default=None, help="must equal the model's cutoff (default: that cutoff)")
    predict.add_argument("--data-dir", default=str(RAW_DATA_DIR), help="folder with the Kaggle CSVs")
    predict.add_argument("--model-dir", default=str(MODELS_DIR))
    predict.add_argument("--out-dir", default=str(FORECASTS_DIR))
    predict.set_defaults(handler=_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"favorita {args.command}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
