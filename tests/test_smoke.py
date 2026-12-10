import numpy as np
import pytest

from favorita.evaluation.metrics import ModelEvaluator, calculate_rmsle


def test_rmsle_is_zero_for_perfect_prediction():
    y = np.array([0.0, 1.0, 10.0, 100.0])
    assert calculate_rmsle(y, y) == pytest.approx(0.0)


def test_rmsle_matches_competition_formula():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 5.0])
    expected = np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))
    assert calculate_rmsle(y_true, y_pred) == pytest.approx(expected)


def test_evaluator_clips_negative_predictions_and_reports_row_count():
    result = ModelEvaluator().evaluate([0.0, 1.0], [-5.0, 1.0])
    assert result["rmsle"] == pytest.approx(0.0)
    assert result["row_count"] == 2


def test_evaluator_rejects_length_mismatch():
    with pytest.raises(ValueError):
        ModelEvaluator().evaluate([1.0, 2.0], [1.0])
