"""
tests/test_ensemble_3d.py
=========================
Test leggeri per l'ensemble 3D: fusione probabilistica e riuso del volume
caricato una sola volta per piu' modelli.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ensemble_3d import fuse_probabilities, predict_ensemble_volume_3d


def test_fuse_probabilities_simple_average() -> None:
    probs_a = torch.tensor(
        [
            [[[0.2]], [[0.6]]],
            [[[0.8]], [[0.4]]],
        ]
    )
    probs_b = torch.tensor(
        [
            [[[0.6]], [[0.2]]],
            [[[0.4]], [[0.8]]],
        ]
    )

    fused = fuse_probabilities({"segresnet": probs_a, "swinunetr": probs_b})

    expected = torch.tensor(
        [
            [[[0.4]], [[0.4]]],
            [[[0.6]], [[0.6]]],
        ]
    )
    torch.testing.assert_close(fused, expected)


def test_fuse_probabilities_weighted_average() -> None:
    probs_a = torch.tensor([[[[0.9]]], [[[0.1]]]])
    probs_b = torch.tensor([[[[0.3]]], [[[0.7]]]])

    fused = fuse_probabilities(
        {"segresnet": probs_a, "swinunetr": probs_b},
        weights={"segresnet": 3.0, "swinunetr": 1.0},
    )

    expected = torch.tensor([[[[0.75]]], [[[0.25]]]])
    torch.testing.assert_close(fused, expected)


def test_fuse_probabilities_rejects_shape_mismatch() -> None:
    probs_a = torch.zeros(2, 4, 4, 4)
    probs_b = torch.zeros(2, 4, 4, 3)

    with pytest.raises(ValueError, match="Shape probabilistica incompatibile"):
        fuse_probabilities({"segresnet": probs_a, "swinunetr": probs_b})


def test_predict_ensemble_volume_loads_subject_once(monkeypatch) -> None:
    shared_image = torch.zeros(1, 4, 2, 1, 1)
    gt = np.array([[[1]], [[2]]], dtype=np.int16)
    calls = {"load": 0, "predict": 0}

    class DummyModel(nn.Module):
        def __init__(self, probs: torch.Tensor) -> None:
            super().__init__()
            self.probs = probs

    probs_seg = torch.tensor(
        [
            [[[0.1]], [[0.1]]],
            [[[0.8]], [[0.2]]],
            [[[0.1]], [[0.7]]],
        ]
    )
    probs_swin = torch.tensor(
        [
            [[[0.1]], [[0.1]]],
            [[[0.6]], [[0.6]]],
            [[[0.3]], [[0.3]]],
        ]
    )

    def fake_load_eval_subject_3d(data_dir, subject_id, num_classes):
        calls["load"] += 1
        assert data_dir == "unused"
        assert subject_id == "subj-001"
        assert num_classes == 3
        return shared_image, gt

    def fake_predict_probs_from_image_3d(
        model, image, device, roi, sw_batch_size=4, overlap=0.5,
    ):
        calls["predict"] += 1
        assert image is shared_image
        assert device == torch.device("cpu")
        assert roi == (2, 1, 1)
        return model.probs

    monkeypatch.setattr(
        "src.ensemble_3d.load_eval_subject_3d", fake_load_eval_subject_3d,
    )
    monkeypatch.setattr(
        "src.ensemble_3d.predict_probs_from_image_3d",
        fake_predict_probs_from_image_3d,
    )

    pred, pred_raw, out_gt = predict_ensemble_volume_3d(
        models_by_arch={
            "segresnet": DummyModel(probs_seg),
            "swinunetr": DummyModel(probs_swin),
        },
        data_dir="unused",
        subject_id="subj-001",
        device=torch.device("cpu"),
        roi=(2, 1, 1),
        num_classes=3,
        apply_postprocessing=False,
    )

    expected = np.array([[[1]], [[2]]], dtype=np.int16)
    assert calls == {"load": 1, "predict": 2}
    np.testing.assert_array_equal(pred_raw, expected)
    np.testing.assert_array_equal(pred, expected)
    np.testing.assert_array_equal(out_gt, gt)
