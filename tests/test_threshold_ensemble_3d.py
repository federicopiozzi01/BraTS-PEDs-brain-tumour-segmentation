"""
Test leggeri per run_threshold_ensemble_3d.py.

La pipeline completa richiede checkpoint e NIfTI reali; qui copriamo la logica
deterministica delle soglie per-classe.
"""

from __future__ import annotations

import numpy as np
import pytest

from run_threshold_ensemble_3d import (
    dice_for_class,
    format_duration,
    remove_small_components_by_class,
    threshold_vector,
)


def test_format_duration() -> None:
    assert format_duration(5.2) == "5s"
    assert format_duration(65.0) == "1m 05s"
    assert format_duration(3661.0) == "1h 01m 01s"


def test_threshold_vector_layout() -> None:
    thresholds = threshold_vector([50, 20, 10, 100])
    assert thresholds.tolist() == [0, 50, 20, 10, 100]


def test_threshold_vector_rejects_wrong_length() -> None:
    with pytest.raises(ValueError):
        threshold_vector([50, 20, 10])


def test_threshold_vector_rejects_negative_values() -> None:
    with pytest.raises(ValueError):
        threshold_vector([50, -1, 10, 100])


def test_dice_for_class_both_empty_is_nan() -> None:
    pred = np.zeros((3, 3, 3), dtype=np.int16)
    gt = np.zeros_like(pred)
    assert np.isnan(dice_for_class(pred, gt, cls=3))


def test_remove_small_components_by_class_uses_class_specific_thresholds() -> None:
    volume = np.zeros((5, 5, 5), dtype=np.int16)
    volume[0, 0, 0] = 1          # ET, componente da 1 voxel
    volume[1, 1, 1] = 3          # CC, componente da 1 voxel

    # ET soglia 2 -> cancellata; CC soglia 0 -> tenuta.
    out = remove_small_components_by_class(volume, thresholds=[0, 2, 0, 0, 0])

    assert out[0, 0, 0] == 0
    assert out[1, 1, 1] == 3
