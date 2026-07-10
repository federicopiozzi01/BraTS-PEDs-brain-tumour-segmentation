#!/usr/bin/env python
"""
run_threshold_ensemble_3d.py
============================
Ensemble SegResNet/SwinUNETR con soglie di post-processing per classe.

Questo script mantiene il post-processing DOPO la fusione dell'ensemble:

    SegResNet probs + SwinUNETR probs -> fusione -> argmax -> soglie per classe

Le soglie indicano quanti voxel deve avere almeno una componente connessa 3D
per essere mantenuta. Una soglia bassa rende il post-processing piu'
conservativo; una soglia alta cancella piu' componenti piccole.

Default: ensemble 50/50 e tuning delle soglie su validation.
Opzionale: passare pesi per-classe gia' trovati con --class-weights.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FG_CLASSES = ("ET", "NET", "CC", "ED")
FG_CLASS_INDICES = (1, 2, 3, 4)


def format_duration(seconds: float) -> str:
    """Formatta una durata in modo leggibile per i log Colab."""
    if not np.isfinite(seconds) or seconds < 0:
        return "?"
    seconds_i = int(round(seconds))
    hours, rem = divmod(seconds_i, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class ProgressTimer:
    """Stima tempo medio per soggetto ed ETA durante le inferenze lunghe."""

    def __init__(self, total: int) -> None:
        self.total = max(1, int(total))
        self.start = time.perf_counter()
        self.last = self.start

    def update(self, done: int) -> str:
        now = time.perf_counter()
        last_step = now - self.last
        self.last = now
        elapsed = now - self.start
        avg = elapsed / max(1, done)
        remaining = avg * max(0, self.total - done)
        return (
            f"last={format_duration(last_step)}  "
            f"avg/subj={format_duration(avg)}  "
            f"elapsed={format_duration(elapsed)}  "
            f"eta={format_duration(remaining)}"
        )


def class_weight_vector(
    foreground_weights: Sequence[float],
    num_classes: int = 5,
    background_weight: float = 0.5,
) -> np.ndarray:
    """Costruisce il vettore [BG, ET, NET, CC, ED] dei pesi di SegResNet."""
    if len(foreground_weights) != num_classes - 1:
        raise ValueError(f"servono {num_classes - 1} pesi foreground ({', '.join(FG_CLASSES)}).")
    weights = np.empty(num_classes, dtype=np.float32)
    weights[0] = float(background_weight)
    weights[1:] = np.asarray(foreground_weights, dtype=np.float32)
    if np.any(weights < 0.0) or np.any(weights > 1.0):
        raise ValueError("tutti i pesi devono stare in [0, 1].")
    return weights


def threshold_vector(
    foreground_thresholds: Sequence[int],
    num_classes: int = 5,
) -> np.ndarray:
    """Costruisce il vettore [BG, ET, NET, CC, ED] delle soglie in voxel."""
    if len(foreground_thresholds) != num_classes - 1:
        raise ValueError(f"servono {num_classes - 1} soglie foreground ({', '.join(FG_CLASSES)}).")
    thresholds = np.zeros(num_classes, dtype=np.int64)
    thresholds[1:] = np.asarray(foreground_thresholds, dtype=np.int64)
    if np.any(thresholds < 0):
        raise ValueError("le soglie devono essere >= 0.")
    return thresholds


def dice_for_class(pred: np.ndarray, gt: np.ndarray, cls: int) -> float:
    """Dice binario per una classe; entrambe vuote -> NaN."""
    pred_mask = pred == cls
    gt_mask = gt == cls
    pred_sum = int(pred_mask.sum())
    gt_sum = int(gt_mask.sum())
    if pred_sum == 0 and gt_sum == 0:
        return float("nan")
    denom = pred_sum + gt_sum
    if denom == 0:
        return float("nan")
    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    return float(2.0 * inter / denom)


def remove_small_components_by_class(
    volume: np.ndarray,
    thresholds: Sequence[int],
    num_classes: int = 5,
) -> np.ndarray:
    """Rimuove componenti piccole usando una soglia diversa per classe.

    Args:
        volume: etichette [H,W,D].
        thresholds: vettore lungo num_classes. thresholds[0] e' ignorata.
        num_classes: numero classi, background incluso.
    """
    import scipy.ndimage

    thr = np.asarray(thresholds, dtype=np.int64)
    if len(thr) != num_classes:
        raise ValueError(f"thresholds deve avere lunghezza {num_classes}.")
    if np.any(thr < 0):
        raise ValueError("le soglie devono essere >= 0.")

    out = volume.copy()
    struct = scipy.ndimage.generate_binary_structure(3, 3)
    for cls in range(1, num_classes):
        min_voxels = int(thr[cls])
        if min_voxels <= 0:
            continue
        binary_mask = volume == cls
        if not binary_mask.any():
            continue
        labeled_array, n_components = scipy.ndimage.label(binary_mask, structure=struct)
        for comp_id in range(1, n_components + 1):
            component_mask = labeled_array == comp_id
            if int(component_mask.sum()) < min_voxels:
                out[component_mask] = 0
    return out


def remove_small_components_one_class(
    volume: np.ndarray,
    cls: int,
    min_voxels: int,
) -> np.ndarray:
    """Versione mirata a una classe, usata per il tuning indipendente."""
    thresholds = np.zeros(int(volume.max()) + 1 if volume.size else cls + 1, dtype=np.int64)
    num_classes = max(len(thresholds), cls + 1, 5)
    thresholds = np.zeros(num_classes, dtype=np.int64)
    thresholds[cls] = int(min_voxels)
    return remove_small_components_by_class(volume, thresholds, num_classes=num_classes)


def _autocast_context(device: "torch.device", amp_dtype: str):
    if amp_dtype == "none" or device.type != "cuda":
        return nullcontext

    import torch

    dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16

    def _ctx():
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)

    return _ctx


def _empty_cuda_cache(device: "torch.device") -> None:
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ensemble con soglie di post-processing per-classe scelte su validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", required=True,
                   help="Root con sottocartelle val/test (es. data/processed_3d).")
    p.add_argument("--segresnet-ckpt", required=True,
                   help="Path al best.pth di SegResNet.")
    p.add_argument("--swinunetr-ckpt", required=True,
                   help="Path al best.pth di SwinUNETR.")
    p.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128])
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--run-name", default="run01")
    p.add_argument("--loss", default="dice_focal")
    p.add_argument("--eval-out-root", default="evaluation_outputs")
    p.add_argument("--out-name", default="threshold_ensemble")
    p.add_argument("--class-weights", type=float, nargs=4, default=None,
                   metavar=("ET", "NET", "CC", "ED"),
                   help="Pesi SegResNet per ET/NET/CC/ED. Default: 0.5 0.5 0.5 0.5.")
    p.add_argument("--background-weight", type=float, default=0.5,
                   help="Peso SegResNet per il background.")
    p.add_argument("--threshold-candidates", type=int, nargs="+",
                   default=[0, 10, 20, 50, 100],
                   help="Soglie candidate in voxel, scelte separatamente per classe.")
    p.add_argument("--manual-thresholds", type=int, nargs=4, default=None,
                   metavar=("ET", "NET", "CC", "ED"),
                   help="Soglie ET/NET/CC/ED. Se passato, salta il tuning.")
    p.add_argument("--sw-batch-size", type=int, default=1,
                   help="Finestre sliding-window processate in parallelo.")
    p.add_argument("--overlap", type=float, default=0.5,
                   help="Overlap tra finestre sliding-window.")
    p.add_argument("--amp-dtype", default="none", choices=["none", "fp16", "bf16"],
                   help="Autocast solo in inferenza.")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--no-export-nifti", dest="export_nifti", action="store_false")
    p.set_defaults(export_nifti=True)
    return p.parse_args(argv)


def _load_models(
    args: argparse.Namespace,
    device: "torch.device",
    roi: Tuple[int, int, int],
) -> tuple[list["nn.Module"], list[str]]:
    from src.models3d import build_model_3d
    from src.train_3d import load_checkpoint

    models = []
    arch_names = []
    for arch, ckpt_path in (("segresnet", args.segresnet_ckpt), ("swinunetr", args.swinunetr_ckpt)):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"checkpoint non trovato per {arch}: {ckpt_path}")
        model = build_model_3d(arch, in_channels=4, num_classes=args.num_classes, roi=roi).to(device)
        load_checkpoint(ckpt_path, model, device=device)
        model.eval()
        models.append(model)
        arch_names.append(arch)
        print(f"  caricato {arch}: {ckpt_path}")
    return models, arch_names


def fuse_two_models(probs_seg, probs_swin, segresnet_class_weights: Sequence[float]):
    """Fonde due tensori [C,H,W,D] con pesi per classe."""
    import torch

    w = torch.as_tensor(segresnet_class_weights, dtype=probs_seg.dtype, device=probs_seg.device)
    view_shape = (len(w),) + (1,) * (probs_seg.ndim - 1)
    w = w.view(view_shape)
    return probs_seg * w + probs_swin * (1.0 - w)


def _metrics_for_prediction(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> Dict[str, float]:
    import torch

    from src.metrics_3d import SegmentationMetrics3D

    metrics = SegmentationMetrics3D(num_classes=num_classes)
    pred_t = torch.from_numpy(pred).long().unsqueeze(0)
    gt_t = torch.from_numpy(gt).long().unsqueeze(0)
    pseudo_logits = torch.nn.functional.one_hot(pred_t, num_classes=num_classes).permute(
        0, 4, 1, 2, 3
    ).float() * 10.0
    metrics.update(pseudo_logits, gt_t)
    return metrics.aggregate_and_reset()


def tune_thresholds_on_split(
    models: Sequence["nn.Module"],
    data_dir: str,
    device: "torch.device",
    roi: Tuple[int, int, int],
    class_weights: Sequence[float],
    args: argparse.Namespace,
) -> tuple[list[int], dict]:
    from src.eval_3d import get_subject_ids, predict_probs_3d

    if len(models) != 2:
        raise ValueError("questo script supporta esattamente due modelli: SegResNet e SwinUNETR.")

    candidates = sorted(set(int(x) for x in args.threshold_candidates))
    if any(x < 0 for x in candidates):
        raise ValueError("le soglie candidate devono essere >= 0.")
    scores = {name: {str(t): [] for t in candidates} for name in FG_CLASSES}
    subject_ids = get_subject_ids(data_dir)
    amp_context = _autocast_context(device, args.amp_dtype)

    print(f"Selezione soglie per-classe su {data_dir} ({len(subject_ids)} soggetti).")
    print(f"Candidati soglia: {candidates}")
    timer = ProgressTimer(len(subject_ids))

    for i, subject_id in enumerate(subject_ids):
        probs_list = []
        gt = None
        for model in models:
            with amp_context():
                probs, gt_i = predict_probs_3d(
                    model, data_dir, subject_id, device, roi=roi,
                    num_classes=args.num_classes, sw_batch_size=args.sw_batch_size,
                    overlap=args.overlap,
                )
            probs_list.append(probs)
            gt = gt_i
            _empty_cuda_cache(device)

        assert gt is not None
        fused = fuse_two_models(probs_list[0], probs_list[1], class_weights)
        pred_raw = fused.argmax(dim=0).numpy().astype(np.int16)

        for cls_idx, cls_name in zip(FG_CLASS_INDICES, FG_CLASSES):
            for threshold in candidates:
                pred = remove_small_components_one_class(pred_raw, cls_idx, threshold)
                d = dice_for_class(pred, gt, cls_idx)
                if not np.isnan(d):
                    scores[cls_name][str(threshold)].append(d)

        print(f"  [{i+1}/{len(subject_ids)}] {subject_id}  {timer.update(i + 1)}")

    selected = []
    report = {
        "selection_split": "val",
        "threshold_candidates": candidates,
        "classes": {},
    }
    for cls_name in FG_CLASSES:
        class_report = {}
        best_threshold = candidates[0]
        best_score = float("-inf")
        for threshold in candidates:
            vals = np.asarray(scores[cls_name][str(threshold)], dtype=np.float64)
            mean_score = float(np.mean(vals)) if len(vals) else float("nan")
            class_report[str(threshold)] = {
                "dice_mean": mean_score,
                "n_subjects": int(len(vals)),
            }
            if not np.isnan(mean_score) and mean_score > best_score:
                best_score = mean_score
                best_threshold = threshold
        selected.append(best_threshold)
        report["classes"][cls_name] = {
            "best_threshold": int(best_threshold),
            "best_dice_mean": best_score,
            "candidates": class_report,
        }

    return selected, report


def evaluate_threshold_ensemble_on_split(
    models: Sequence["nn.Module"],
    data_dir: str,
    device: "torch.device",
    roi: Tuple[int, int, int],
    class_weights: Sequence[float],
    thresholds: Sequence[int],
    args: argparse.Namespace,
    export_nifti_dir: Optional[str] = None,
    raw_data_dir: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    from src.eval_3d import (
        get_subject_ids,
        load_subject_affine,
        predict_probs_3d,
        save_prediction_nifti,
    )

    if export_nifti_dir is not None and raw_data_dir is None:
        raise ValueError("raw_data_dir e' richiesto quando export_nifti_dir e' fornito.")

    threshold_vec = threshold_vector(thresholds, num_classes=args.num_classes)
    subject_ids = get_subject_ids(data_dir)
    amp_context = _autocast_context(device, args.amp_dtype)
    per_subject: Dict[str, Dict[str, float]] = {}

    print(f"Valutazione test con soglie [BG,ET,NET,CC,ED]={threshold_vec.tolist()}")
    timer = ProgressTimer(len(subject_ids))
    for i, subject_id in enumerate(subject_ids):
        probs_list = []
        gt = None
        for model in models:
            with amp_context():
                probs, gt_i = predict_probs_3d(
                    model, data_dir, subject_id, device, roi=roi,
                    num_classes=args.num_classes, sw_batch_size=args.sw_batch_size,
                    overlap=args.overlap,
                )
            probs_list.append(probs)
            gt = gt_i
            _empty_cuda_cache(device)

        assert gt is not None
        fused = fuse_two_models(probs_list[0], probs_list[1], class_weights)
        pred_raw = fused.argmax(dim=0).numpy().astype(np.int16)
        pred = remove_small_components_by_class(
            pred_raw, threshold_vec, num_classes=args.num_classes,
        )
        per_subject[subject_id] = _metrics_for_prediction(pred, gt, args.num_classes)

        if export_nifti_dir is not None:
            affine, header = load_subject_affine(raw_data_dir, subject_id)
            out_path = os.path.join(export_nifti_dir, f"{subject_id}_pred.nii.gz")
            save_prediction_nifti(pred, affine, header, out_path)

        print(f"  [{i+1}/{len(subject_ids)}] {subject_id}  "
              f"dice_fg={per_subject[subject_id]['dice_mean_fg']:.4f}  "
              f"{timer.update(i + 1)}")
    return per_subject


def _load_single_model_metrics(eval_out_root: str, run_name: str, arch: str, loss: str) -> Optional[dict]:
    path = os.path.join(eval_out_root, run_name, f"{arch}_{loss}", "test_3d_metrics.json")
    if not os.path.isfile(path):
        print(f"[warn] {path} non trovato: {arch} escluso dal confronto test.")
        return None
    with open(path) as f:
        return json.load(f)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    import torch

    from src.ensemble_3d import compare_ensemble_vs_best_single, ensemble_acceptance_verdict
    from src.eval_3d import summarize_metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roi = tuple(args.roi)
    print(f"PyTorch {torch.__version__} | device={device}")

    try:
        models, arch_names = _load_models(args, device, roi)
        fg_weights = args.class_weights if args.class_weights is not None else [0.5, 0.5, 0.5, 0.5]
        class_weights = class_weight_vector(
            fg_weights, num_classes=args.num_classes, background_weight=args.background_weight,
        )
    except Exception as exc:
        print(f"[ERRORE] {exc}")
        return 1

    print(f"Ensemble class weights SegResNet [BG,ET,NET,CC,ED]={class_weights.tolist()}")

    out_dir = os.path.join(args.eval_out_root, args.run_name, args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.manual_thresholds is None:
        val_dir = os.path.join(args.data_root, "val")
        thresholds, val_report = tune_thresholds_on_split(
            models, val_dir, device, roi, class_weights, args,
        )
        with open(os.path.join(out_dir, "val_threshold_search.json"), "w") as f:
            json.dump(
                {
                    "class_weights_segresnet": {
                        "BG": float(class_weights[0]),
                        **{name: float(w) for name, w in zip(FG_CLASSES, class_weights[1:])},
                    },
                    **val_report,
                },
                f,
                indent=2,
            )
        print("\nSoglie scelte su validation:")
        for name, threshold in zip(FG_CLASSES, thresholds):
            print(f"  {name}: {threshold} voxel")
    else:
        thresholds = [int(x) for x in args.manual_thresholds]
        threshold_vector(thresholds, num_classes=args.num_classes)
        print("\nUso soglie manuali:")
        for name, threshold in zip(FG_CLASSES, thresholds):
            print(f"  {name}: {threshold} voxel")

    test_dir = os.path.join(args.data_root, "test")
    nifti_dir = os.path.join(out_dir, "nifti_predictions") if args.export_nifti else None
    per_subject_test = evaluate_threshold_ensemble_on_split(
        models, test_dir, device, roi, class_weights, thresholds, args,
        export_nifti_dir=nifti_dir,
        raw_data_dir=test_dir if nifti_dir is not None else None,
    )
    test_summary = summarize_metrics(per_subject_test)

    with open(os.path.join(out_dir, "test_3d_metrics.json"), "w") as f:
        json.dump(
            {
                "arch_names": arch_names,
                "class_weights_segresnet": {
                    "BG": float(class_weights[0]),
                    **{name: float(w) for name, w in zip(FG_CLASSES, class_weights[1:])},
                },
                "thresholds": {
                    "BG": 0,
                    **{name: int(t) for name, t in zip(FG_CLASSES, thresholds)},
                },
                "per_subject": per_subject_test,
                "summary": test_summary,
            },
            f,
            indent=2,
        )
    print(f"  [eval] risultati ensemble con soglie per-classe -> {out_dir}")

    single_results = {}
    for arch in ("segresnet", "swinunetr"):
        data = _load_single_model_metrics(args.eval_out_root, args.run_name, arch, args.loss)
        if data is not None:
            single_results[arch] = data

    if single_results:
        best_arch = max(
            single_results,
            key=lambda a: single_results[a]["summary"].get("dice_mean_fg_mean", float("-inf")),
        )
        comparison = compare_ensemble_vs_best_single(
            per_subject_test, single_results[best_arch]["per_subject"], metric_key="dice_mean_fg",
        )
        verdict = ensemble_acceptance_verdict(comparison, alpha=args.alpha)
        with open(os.path.join(out_dir, "ensemble_comparison.json"), "w") as f:
            json.dump(
                {
                    "best_single_arch": best_arch,
                    "thresholds": {name: int(t) for name, t in zip(FG_CLASSES, thresholds)},
                    "verdict": verdict,
                },
                f,
                indent=2,
            )
        verdict_str = "ACCETTATO" if verdict["accepted"] else "NON accettato"
        print(f"\nMiglior singolo: {best_arch}")
        print(f"Wilcoxon p={comparison['p_value']:.4f}, mean_diff={comparison['mean_diff']:+.4f}")
        print(f"Verdetto: threshold ensemble {verdict_str}")
    else:
        print("\n[warn] metriche single-model mancanti: confronto statistico saltato.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
