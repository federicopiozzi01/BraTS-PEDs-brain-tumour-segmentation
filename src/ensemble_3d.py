"""
src/ensemble_3d.py
==================
Ensemble 3D SegResNet + SwinUNETR per BraTS-PEDs.

L'ensemble lavora sulle probabilita' post-softmax, non sulle label discrete:
ogni modello produce una mappa [C,H,W,D], le mappe vengono fuse con soft voting,
poi si applica un unico argmax finale seguito dal post-processing opzionale.
"""

from __future__ import annotations

import os
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .constants import NUM_CLASSES
from .eval_3d import (
    get_subject_ids,
    load_eval_subject_3d,
    load_subject_affine,
    predict_probs_from_image_3d,
    remove_small_components,
    save_prediction_nifti,
)
from .metrics_3d import SegmentationMetrics3D
from .models3d import build_model_3d
from .train_3d import load_checkpoint


def _normalized_weights(
    archs: Tuple[str, ...],
    weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Ritorna pesi normalizzati con somma 1 per le architetture richieste."""
    if not archs:
        raise ValueError("La lista di architetture ensemble non puo' essere vuota.")

    raw: Dict[str, float] = {}
    total = 0.0
    for arch in archs:
        if weights is not None and arch not in weights:
            raise ValueError(f"Peso ensemble mancante per {arch}.")
        weight = 1.0 if weights is None else float(weights[arch])
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"Peso ensemble non valido per {arch}: {weight}")
        raw[arch] = weight
        total += weight

    if total <= 0:
        raise ValueError("La somma dei pesi ensemble deve essere > 0.")

    return {arch: weight / total for arch, weight in raw.items()}


def load_ensemble_models_3d(
    checkpoints_by_arch: Mapping[str, str],
    device: torch.device,
    roi: Tuple[int, int, int],
    num_classes: int = NUM_CLASSES,
    in_channels: int = 4,
) -> Dict[str, nn.Module]:
    """Costruisce e carica i modelli dell'ensemble dai rispettivi checkpoint.

    Args:
        checkpoints_by_arch: Mappa architettura -> path del best.pth.
        device: Device su cui caricare i modelli.
        roi: ROI usata per costruire i modelli 3D.
        num_classes: Numero di classi di output.
        in_channels: Numero di modalita' MRI in input.

    Returns:
        Dict architettura -> modello in eval mode su `device`.
    """
    if not checkpoints_by_arch:
        raise ValueError("checkpoints_by_arch non puo' essere vuoto.")

    models: Dict[str, nn.Module] = {}
    for arch, ckpt_path in checkpoints_by_arch.items():
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint non trovato per {arch}: {ckpt_path}")

        model = build_model_3d(
            arch, in_channels=in_channels, num_classes=num_classes, roi=roi,
        ).to(device)
        load_checkpoint(ckpt_path, model, device=device)
        model.eval()
        models[arch] = model

    return models


def fuse_probabilities(
    probs_by_arch: Mapping[str, torch.Tensor],
    weights: Optional[Mapping[str, float]] = None,
) -> torch.Tensor:
    """Fonde mappe probabilistiche [C,H,W,D] tramite soft voting.

    Args:
        probs_by_arch: Mappa architettura -> probabilita' softmax [C,H,W,D].
        weights: Pesi opzionali per architettura. Se None, usa media semplice.

    Returns:
        Tensor [C,H,W,D] con probabilita' fuse.
    """
    if not probs_by_arch:
        raise ValueError("probs_by_arch non puo' essere vuoto.")

    first_shape: tuple[int, ...] | None = None
    fused: torch.Tensor | None = None
    norm_weights = _normalized_weights(tuple(probs_by_arch.keys()), weights)

    for arch, probs in probs_by_arch.items():
        if first_shape is None:
            first_shape = tuple(probs.shape)
        elif tuple(probs.shape) != first_shape:
            raise ValueError(
                f"Shape probabilistica incompatibile per {arch}: "
                f"{tuple(probs.shape)} != {first_shape}"
            )

        contribution = probs.float() * norm_weights[arch]
        fused = contribution if fused is None else fused + contribution

    if fused is None:
        raise ValueError("probs_by_arch non puo' essere vuoto.")

    return fused


@torch.no_grad()
def predict_ensemble_volume_3d(
    models_by_arch: Mapping[str, nn.Module],
    data_dir: str,
    subject_id: str,
    device: torch.device,
    roi: Tuple[int, int, int],
    num_classes: int = NUM_CLASSES,
    weights: Optional[Mapping[str, float]] = None,
    sw_batch_size: int = 4,
    overlap: float = 0.5,
    apply_postprocessing: bool = True,
    min_component_voxels: int = 50,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predice un soggetto fondendo le probabilita' di piu' modelli.

    Il volume viene caricato una sola volta, poi lo stesso tensore viene passato
    a tutti i modelli dell'ensemble.

    Returns:
        pred: np.ndarray [H,W,D] int16 post-processato, se richiesto.
        pred_raw: np.ndarray [H,W,D] int16 prima del post-processing.
        gt: np.ndarray [H,W,D] int16 ground-truth.
    """
    if not models_by_arch:
        raise ValueError("models_by_arch non puo' essere vuoto.")

    image, gt = load_eval_subject_3d(
        data_dir=data_dir, subject_id=subject_id, num_classes=num_classes,
    )

    norm_weights = _normalized_weights(tuple(models_by_arch.keys()), weights)
    fused_probs: torch.Tensor | None = None
    reference_shape: tuple[int, ...] | None = None

    for arch, model in models_by_arch.items():
        probs = predict_probs_from_image_3d(
            model=model,
            image=image,
            device=device,
            roi=roi,
            sw_batch_size=sw_batch_size,
            overlap=overlap,
        )

        if reference_shape is None:
            reference_shape = tuple(probs.shape)
        elif tuple(probs.shape) != reference_shape:
            raise ValueError(
                f"Shape probabilistica incompatibile per {arch}: "
                f"{tuple(probs.shape)} != {reference_shape}"
            )

        contribution = probs.float() * norm_weights[arch]
        fused_probs = contribution if fused_probs is None else fused_probs + contribution

    if fused_probs is None:
        raise ValueError("models_by_arch non puo' essere vuoto.")

    pred_raw = fused_probs.argmax(dim=0).numpy().astype(np.int16)

    pred = pred_raw
    if apply_postprocessing:
        pred = remove_small_components(
            pred_raw, num_classes=num_classes, min_voxels=min_component_voxels,
        )

    return pred, pred_raw, gt


def _labels_to_pseudo_logits(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Converte label [H,W,D] in pseudo-logits [1,C,H,W,D] per le metriche."""
    labels_t = torch.from_numpy(labels).long().unsqueeze(0)
    return torch.nn.functional.one_hot(labels_t, num_classes=num_classes).permute(
        0, 4, 1, 2, 3
    ).float() * 10.0


def evaluate_ensemble_test_set_3d(
    models_by_arch: Mapping[str, nn.Module],
    data_dir: str,
    device: torch.device,
    roi: Tuple[int, int, int],
    num_classes: int = NUM_CLASSES,
    weights: Optional[Mapping[str, float]] = None,
    apply_postprocessing: bool = True,
    min_component_voxels: int = 50,
    export_nifti_dir: Optional[str] = None,
    raw_data_dir: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """Valuta l'ensemble sull'intero test set.

    L'output e' coerente con src.eval_3d.evaluate_test_set_3d:
    {subject_id: {dice_ET: ..., hd95_ET: ..., dice_mean_fg: ...}}.
    """
    if export_nifti_dir is not None and raw_data_dir is None:
        raise ValueError("raw_data_dir e' richiesto quando export_nifti_dir e' fornito.")

    subject_ids = get_subject_ids(data_dir)
    print(f"Valutazione ensemble 3D su {len(subject_ids)} soggetti test...")

    per_subject_metrics: Dict[str, Dict[str, float]] = {}

    for i, subject_id in enumerate(subject_ids):
        pred, pred_raw, gt = predict_ensemble_volume_3d(
            models_by_arch=models_by_arch,
            data_dir=data_dir,
            subject_id=subject_id,
            device=device,
            roi=roi,
            num_classes=num_classes,
            weights=weights,
            apply_postprocessing=apply_postprocessing,
            min_component_voxels=min_component_voxels,
        )

        metrics = SegmentationMetrics3D(num_classes=num_classes)
        pseudo_logits = _labels_to_pseudo_logits(pred, num_classes=num_classes)
        gt_t = torch.from_numpy(gt).long().unsqueeze(0)
        metrics.update(pseudo_logits, gt_t)
        per_subject_metrics[subject_id] = metrics.aggregate_and_reset()

        if export_nifti_dir is not None:
            affine, header = load_subject_affine(raw_data_dir, subject_id)
            out_path = os.path.join(export_nifti_dir, f"{subject_id}_pred.nii.gz")
            save_prediction_nifti(pred, affine, header, out_path)

        print(
            f"  [{i + 1}/{len(subject_ids)}] {subject_id}  "
            f"dice_fg={per_subject_metrics[subject_id]['dice_mean_fg']:.4f}",
            end="\r",
        )

    print()
    return per_subject_metrics
