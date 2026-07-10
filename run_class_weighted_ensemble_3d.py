#!/usr/bin/env python
"""
run_class_weighted_ensemble_3d.py
=================================
Ensemble SegResNet/SwinUNETR con pesi specifici per classe.

Rispetto all'ensemble pesato globale, qui il peso di SegResNet puo' cambiare
per ciascuna sub-regione foreground:

    score_ET  = w_ET  * p_seg_ET  + (1 - w_ET)  * p_swin_ET
    score_NET = w_NET * p_seg_NET + (1 - w_NET) * p_swin_NET
    score_CC  = w_CC  * p_seg_CC  + (1 - w_CC)  * p_swin_CC
    score_ED  = w_ED  * p_seg_ED  + (1 - w_ED)  * p_swin_ED

Il background usa un peso separato, di default 0.5. I pesi vengono scelti sul
validation set, una classe alla volta, massimizzando il Dice della classe.
Il test set viene valutato una sola volta con i pesi scelti.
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


def two_model_weight_grid(step: float) -> list[float]:
    """Crea la griglia dei pesi di SegResNet; SwinUNETR riceve 1-w."""
    if step <= 0 or step > 1:
        raise ValueError("--weight-step deve essere in (0, 1].")
    values = list(np.arange(0.0, 1.0 + step / 2.0, step))
    if not values or values[-1] < 1.0:
        values.append(1.0)
    return [round(float(v), 6) for v in np.clip(values, 0.0, 1.0)]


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
        raise ValueError(
            f"foreground_weights deve avere {num_classes - 1} valori "
            f"({', '.join(FG_CLASSES)})."
        )
    weights = np.empty(num_classes, dtype=np.float32)
    weights[0] = float(background_weight)
    weights[1:] = np.asarray(foreground_weights, dtype=np.float32)
    if np.any(weights < 0.0) or np.any(weights > 1.0):
        raise ValueError("tutti i pesi devono stare in [0, 1].")
    return weights


def dice_for_class(pred: np.ndarray, gt: np.ndarray, cls: int) -> float:
    """Dice binario per una classe.

    Se predizione e ground truth sono entrambe vuote, ritorna NaN: per il tuning
    per-classe quel soggetto non aggiunge informazione positiva. Se la GT e'
    vuota ma la predizione contiene falsi positivi, il Dice e' 0.
    """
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
        description="Ensemble SegResNet+SwinUNETR con pesi per-classe scelti su validation.",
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
    p.add_argument("--out-name", default="class_weighted_ensemble")
    p.add_argument("--weight-step", type=float, default=0.1,
                   help="Passo della griglia dei pesi per ogni classe.")
    p.add_argument("--manual-class-weights", type=float, nargs=4, default=None,
                   metavar=("ET", "NET", "CC", "ED"),
                   help="Pesi SegResNet per ET/NET/CC/ED. Se passato, salta il tuning.")
    p.add_argument("--background-weight", type=float, default=0.5,
                   help="Peso SegResNet per il background; SwinUNETR usa 1-w.")
    p.add_argument("--default-foreground-weight", type=float, default=0.5,
                   help="Peso usato sulle altre classi mentre si sceglie una classe.")
    p.add_argument("--sw-batch-size", type=int, default=1,
                   help="Finestre sliding-window processate in parallelo.")
    p.add_argument("--overlap", type=float, default=0.5,
                   help="Overlap tra finestre sliding-window.")
    p.add_argument("--amp-dtype", default="none", choices=["none", "fp16", "bf16"],
                   help="Autocast solo in inferenza.")
    p.add_argument("--no-postprocessing", dest="postprocessing", action="store_false",
                   help="Disattiva remove_small_components.")
    p.set_defaults(postprocessing=True)
    p.add_argument("--eval-min-component-voxels", type=int, default=50)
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


def fuse_two_models_per_class(probs_seg, probs_swin, segresnet_class_weights: Sequence[float]):
    """Fonde due tensori [C,H,W,D] usando un peso diverso per canale/classe."""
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


def tune_class_weights_on_split(
    models: Sequence["nn.Module"],
    data_dir: str,
    device: "torch.device",
    roi: Tuple[int, int, int],
    args: argparse.Namespace,
) -> tuple[list[float], dict]:
    from src.eval_3d import get_subject_ids, predict_probs_3d, remove_small_components

    if len(models) != 2:
        raise ValueError("questo script supporta esattamente due modelli: SegResNet e SwinUNETR.")

    candidates = two_model_weight_grid(args.weight_step)
    subject_ids = get_subject_ids(data_dir)
    amp_context = _autocast_context(device, args.amp_dtype)
    scores = {name: {str(w): [] for w in candidates} for name in FG_CLASSES}

    print(f"Selezione pesi per-classe su {data_dir} ({len(subject_ids)} soggetti).")
    print(f"Candidati per classe: {candidates}")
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
        probs_seg, probs_swin = probs_list
        for cls_idx, cls_name in zip(FG_CLASS_INDICES, FG_CLASSES):
            for w in candidates:
                fg_weights = [args.default_foreground_weight] * (args.num_classes - 1)
                fg_weights[cls_idx - 1] = w
                weight_vec = class_weight_vector(
                    fg_weights, num_classes=args.num_classes,
                    background_weight=args.background_weight,
                )
                fused = fuse_two_models_per_class(probs_seg, probs_swin, weight_vec)
                pred_raw = fused.argmax(dim=0).numpy().astype(np.int16)
                pred = pred_raw
                if args.postprocessing:
                    pred = remove_small_components(
                        pred_raw, num_classes=args.num_classes,
                        min_voxels=args.eval_min_component_voxels,
                    )
                d = dice_for_class(pred, gt, cls_idx)
                if not np.isnan(d):
                    scores[cls_name][str(w)].append(d)

        print(f"  [{i+1}/{len(subject_ids)}] {subject_id}  {timer.update(i + 1)}")

    selected = []
    report = {
        "selection_split": "val",
        "background_weight": args.background_weight,
        "default_foreground_weight": args.default_foreground_weight,
        "classes": {},
    }
    for cls_name in FG_CLASSES:
        class_report = {}
        best_w = candidates[0]
        best_score = float("-inf")
        for w in candidates:
            vals = np.asarray(scores[cls_name][str(w)], dtype=np.float64)
            mean_score = float(np.mean(vals)) if len(vals) else float("nan")
            class_report[str(w)] = {
                "dice_mean": mean_score,
                "n_subjects": int(len(vals)),
            }
            if not np.isnan(mean_score) and mean_score > best_score:
                best_score = mean_score
                best_w = w
        selected.append(best_w)
        report["classes"][cls_name] = {
            "best_weight_segresnet": best_w,
            "best_weight_swinunetr": round(1.0 - best_w, 6),
            "best_dice_mean": best_score,
            "candidates": class_report,
        }

    return selected, report


def evaluate_class_weighted_on_split(
    models: Sequence["nn.Module"],
    data_dir: str,
    device: "torch.device",
    roi: Tuple[int, int, int],
    foreground_weights: Sequence[float],
    args: argparse.Namespace,
    export_nifti_dir: Optional[str] = None,
    raw_data_dir: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    from src.eval_3d import (
        get_subject_ids,
        load_subject_affine,
        predict_probs_3d,
        remove_small_components,
        save_prediction_nifti,
    )

    if export_nifti_dir is not None and raw_data_dir is None:
        raise ValueError("raw_data_dir e' richiesto quando export_nifti_dir e' fornito.")

    weight_vec = class_weight_vector(
        foreground_weights, num_classes=args.num_classes,
        background_weight=args.background_weight,
    )
    subject_ids = get_subject_ids(data_dir)
    amp_context = _autocast_context(device, args.amp_dtype)
    per_subject: Dict[str, Dict[str, float]] = {}

    print(f"Valutazione test con pesi [BG,ET,NET,CC,ED]={weight_vec.tolist()}")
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
        fused = fuse_two_models_per_class(probs_list[0], probs_list[1], weight_vec)
        pred_raw = fused.argmax(dim=0).numpy().astype(np.int16)
        pred = pred_raw
        if args.postprocessing:
            pred = remove_small_components(
                pred_raw, num_classes=args.num_classes,
                min_voxels=args.eval_min_component_voxels,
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
    except Exception as exc:
        print(f"[ERRORE] {exc}")
        return 1

    out_dir = os.path.join(args.eval_out_root, args.run_name, args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.manual_class_weights is None:
        val_dir = os.path.join(args.data_root, "val")
        foreground_weights, val_report = tune_class_weights_on_split(models, val_dir, device, roi, args)
        with open(os.path.join(out_dir, "val_class_weight_search.json"), "w") as f:
            json.dump(val_report, f, indent=2)
        print("\nPesi scelti su validation:")
        for name, w in zip(FG_CLASSES, foreground_weights):
            print(f"  {name}: SegResNet={w:.2f}, SwinUNETR={1.0 - w:.2f}")
    else:
        foreground_weights = [float(w) for w in args.manual_class_weights]
        class_weight_vector(
            foreground_weights, num_classes=args.num_classes,
            background_weight=args.background_weight,
        )
        print("\nUso pesi manuali:")
        for name, w in zip(FG_CLASSES, foreground_weights):
            print(f"  {name}: SegResNet={w:.2f}, SwinUNETR={1.0 - w:.2f}")

    test_dir = os.path.join(args.data_root, "test")
    nifti_dir = os.path.join(out_dir, "nifti_predictions") if args.export_nifti else None
    per_subject_test = evaluate_class_weighted_on_split(
        models, test_dir, device, roi, foreground_weights, args,
        export_nifti_dir=nifti_dir,
        raw_data_dir=test_dir if nifti_dir is not None else None,
    )
    test_summary = summarize_metrics(per_subject_test)
    weight_vec = class_weight_vector(
        foreground_weights, num_classes=args.num_classes,
        background_weight=args.background_weight,
    )
    with open(os.path.join(out_dir, "test_3d_metrics.json"), "w") as f:
        json.dump(
            {
                "arch_names": arch_names,
                "class_weights_segresnet": {
                    "BG": float(weight_vec[0]),
                    **{name: float(w) for name, w in zip(FG_CLASSES, foreground_weights)},
                },
                "class_weights_swinunetr": {
                    "BG": float(1.0 - weight_vec[0]),
                    **{name: float(1.0 - w) for name, w in zip(FG_CLASSES, foreground_weights)},
                },
                "per_subject": per_subject_test,
                "summary": test_summary,
            },
            f,
            indent=2,
        )
    print(f"  [eval] risultati ensemble per-classe -> {out_dir}")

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
                    "class_weights_segresnet": {
                        "BG": float(weight_vec[0]),
                        **{name: float(w) for name, w in zip(FG_CLASSES, foreground_weights)},
                    },
                    "verdict": verdict,
                },
                f,
                indent=2,
            )
        verdict_str = "ACCETTATO" if verdict["accepted"] else "NON accettato"
        print(f"\nMiglior singolo: {best_arch}")
        print(f"Wilcoxon p={comparison['p_value']:.4f}, mean_diff={comparison['mean_diff']:+.4f}")
        print(f"Verdetto: ensemble per-classe {verdict_str}")
    else:
        print("\n[warn] metriche single-model mancanti: confronto statistico saltato.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
