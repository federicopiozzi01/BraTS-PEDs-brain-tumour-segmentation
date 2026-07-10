"""
tests/test_weighted_ensemble_3d.py
==================================
Test leggeri per l'entrypoint run_weighted_ensemble_3d.py.

Coprono solo la logica deterministica di scelta/normalizzazione dei pesi: la
pipeline completa di inferenza resta intenzionalmente fuori da questi unit test
perche' richiede volumi NIfTI reali e checkpoint 3D.
"""

from __future__ import annotations

import pytest

from run_weighted_ensemble_3d import format_duration, normalize_weights, two_model_weight_grid


def test_normalize_weights_sums_to_one() -> None:
    weights = normalize_weights([2.0, 1.0], expected_len=2)
    assert weights == pytest.approx([2.0 / 3.0, 1.0 / 3.0])
    assert sum(weights) == pytest.approx(1.0)


def test_format_duration() -> None:
    assert format_duration(5.2) == "5s"
    assert format_duration(65.0) == "1m 05s"
    assert format_duration(3661.0) == "1h 01m 01s"


def test_normalize_weights_rejects_wrong_length() -> None:
    with pytest.raises(ValueError):
        normalize_weights([1.0], expected_len=2)


def test_normalize_weights_rejects_non_positive_sum() -> None:
    with pytest.raises(ValueError):
        normalize_weights([0.0, 0.0], expected_len=2)


def test_two_model_weight_grid_default_shape() -> None:
    grid = two_model_weight_grid(0.25)
    assert grid == [
        [0.0, 1.0],
        [0.25, 0.75],
        [0.5, 0.5],
        [0.75, 0.25],
        [1.0, 0.0],
    ]


def test_two_model_weight_grid_always_includes_extremes() -> None:
    grid = two_model_weight_grid(0.3)
    assert grid[0] == [0.0, 1.0]
    assert grid[-1] == [1.0, 0.0]


def test_two_model_weight_grid_rejects_invalid_step() -> None:
    with pytest.raises(ValueError):
        two_model_weight_grid(0.0)
    with pytest.raises(ValueError):
        two_model_weight_grid(1.5)
