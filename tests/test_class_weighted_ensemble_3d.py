"""
Test leggeri per run_class_weighted_ensemble_3d.py.

Non eseguono inferenza 3D: verificano solo la logica deterministica dei pesi
per-classe e del Dice usato nella selezione su validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from run_class_weighted_ensemble_3d import (
    class_weight_vector,
    dice_for_class,
    format_duration,
    two_model_weight_grid,
)


def test_two_model_weight_grid_includes_extremes() -> None:
    assert two_model_weight_grid(0.5) == [0.0, 0.5, 1.0]
    assert two_model_weight_grid(0.3)[0] == 0.0
    assert two_model_weight_grid(0.3)[-1] == 1.0


def test_format_duration() -> None:
    assert format_duration(5.2) == "5s"
    assert format_duration(65.0) == "1m 05s"
    assert format_duration(3661.0) == "1h 01m 01s"


def test_class_weight_vector_layout() -> None:
    weights = class_weight_vector([0.1, 0.2, 0.8, 0.4], background_weight=0.5)
    assert weights.tolist() == pytest.approx([0.5, 0.1, 0.2, 0.8, 0.4])


def test_class_weight_vector_rejects_wrong_length() -> None:
    with pytest.raises(ValueError):
        class_weight_vector([0.1, 0.2, 0.3], background_weight=0.5)


def test_class_weight_vector_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        class_weight_vector([0.1, 0.2, 1.2, 0.4], background_weight=0.5)


def test_dice_for_class_perfect_prediction() -> None:
    gt = np.array([[[0, 1], [1, 0]]])
    pred = gt.copy()
    assert dice_for_class(pred, gt, cls=1) == pytest.approx(1.0)


def test_dice_for_class_false_positive_when_gt_absent_is_zero() -> None:
    gt = np.zeros((1, 2, 2), dtype=np.int16)
    pred = np.zeros_like(gt)
    pred[0, 0, 0] = 3
    assert dice_for_class(pred, gt, cls=3) == pytest.approx(0.0)


def test_dice_for_class_both_empty_is_nan() -> None:
    gt = np.zeros((1, 2, 2), dtype=np.int16)
    pred = np.zeros_like(gt)
    assert np.isnan(dice_for_class(pred, gt, cls=4))
