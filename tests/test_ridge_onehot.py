"""Phase 2-3 acceptance tests: Ridge with one-hot integer columns.

Source: Phase 2-3 contract (Lead, 2026-12-11) item 8.
"""

import numpy as np

from favorita.config import HORIZON
from favorita.validation.folds import build_validation_folds

ONEHOT = ["dayofweek", "day"]


def _frames(data):
    from favorita.features.presets import build_fold_dataset

    fold = build_validation_folds(data.sales, n_folds=1, horizon_days=HORIZON).iloc[0]
    return build_fold_dataset(
        data.sales, fold, design="direct", n_cutoffs=4, step_days=7, horizon=HORIZON, stores_df=data.stores
    )


# Contract 8: get_params includes onehot_columns
def test_ridge_onehot_get_params():
    from favorita.models.linear import RidgeModel

    model = RidgeModel(onehot_columns=list(ONEHOT), alpha=2.0)
    params = model.get_params()
    assert list(params["onehot_columns"]) == ONEHOT
    assert params["alpha"] == 2.0


# Contract 8: fits on a design-B frame; predictions finite; the encoding changes the model
def test_ridge_onehot_fits_and_predicts(data):
    from favorita.models.linear import RidgeModel

    train_df, valid_df, columns = _frames(data)
    assert set(ONEHOT) <= set(columns)
    y = train_df["sales"].to_numpy(dtype=float)

    onehot = RidgeModel(onehot_columns=list(ONEHOT)).fit(train_df[columns], y)
    pred = np.asarray(onehot.predict(valid_df[columns]), dtype=float)
    assert pred.shape == (len(valid_df),)
    assert np.isfinite(pred).all()

    plain = RidgeModel().fit(train_df[columns], y)
    plain_pred = np.asarray(plain.predict(valid_df[columns]), dtype=float)
    assert not np.allclose(pred, plain_pred), "onehot_columns had no effect"


# Contract 8: runs through the pipeline's model factory (model_config params)
def test_ridge_onehot_via_run_fold(data):
    from favorita.pipeline import run_fold

    train_df, valid_df, columns = _frames(data)
    _, predictions, metrics = run_fold(
        fold_id=1,
        train_fold_df=train_df,
        valid_fold_df=valid_df,
        feature_columns=columns,
        target_col="sales",
        model_config={
            "model_name": "ridge_G5_onehot",
            "model_family": "ridge",
            "params": {"onehot_columns": list(ONEHOT)},
        },
    )
    assert np.isfinite(predictions["y_pred"].to_numpy(dtype=float)).all()
    assert np.isfinite(float(metrics["rmsle"].iloc[0]))
