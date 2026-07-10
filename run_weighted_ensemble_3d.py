#!/usr/bin/env python
"""
run_weighted_ensemble_3d.py
===========================
Ensemble pesato SegResNet/SwinUNETR con selezione dei pesi sul validation set.

Questo entrypoint estende l'ensemble 50/50 di run_ensemble_3d.py senza
modificare il comportamento storico del progetto:

1. carica i best.pth gia' allenati;
2. valuta una griglia di pesi su data/processed_3d/val;
3. sceglie i pesi che massimizzano una metrica di validation
   (default: dice_mean_fg_mean);
4. valuta UNA SOLA volta sul test set con quei pesi;
5. salva metriche, predizioni NIfTI e confronto statistico.

Nota metodologica: il test set non viene mai usato per scegliere i pesi.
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


def normalize_weights(weights: Sequence[float], expected_len: Optional[int] = None) -> list[float]:
    """Normalizza una lista di pesi a somma 1."""
    w = [float(x) for x in weights]
    if expected_len is not None and len(w) != expected_len:
        raise ValueError(f"attesi {expected_len} pesi, ricevuti {len(w)}.")
    if not w:
        raise ValueError("serve almeno un peso.")
    total = sum(w)
    if total <= 0:
        raise ValueError("i pesi devono sommare a un valore positivo.")
    return [x / total for x in w]


def two_model_weight_grid(step: float) -> list[list[float]]:
    """Crea una griglia [w, 1-w] per un ensemble a due modelli."""
    if step <= 0 or step > 1:
        raise ValueError("--weight-step deve essere in (0, 1].")

    values = list(np.arange(0.0, 1.0 + step / 2.0, step))
    if not values or values[-1] < 1.0:
        values.append(1.0)
    values = np.clip(values, 0.0, 1.0)
    # Arrotondare evita output tipo 0.30000000000000004.
    return [[round(float(w), 6), round(float(1.0 - w), 6)] for w in values]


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


def _autocast_context(device: "torch.device", amp_dtype: str):
    """Ritorna una factory di context manager per autocast in inferenza."""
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
        description="Ensemble pesato SegResNet+SwinUNETR con tuning dei pesi su validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", required=True,
                   help="Root con sottocartelle val/test (es. data/processed_3d).")
    p.add_argument("--segresnet-ckpt", default=None,
                   help="Path al best.pth di SegResNet.")
    p.add_argument("--swinunetr-ckpt", default=None,
                   help="Path al best.pth di SwinUNETR.")
    p.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128],
                   help="Dimensione della finestra scorrevole usata in training.")
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--run-name", default="run01",
                   help="Nome run usato per checkpoint e evaluation_outputs.")
    p.add_argument("--loss", default="dice_focal",
                   help="Loss delle run singole, usata per ritrovare i JSON single-model.")
    p.add_argument("--eval-out-root", default="evaluation_outputs")
    p.add_argument("--out-name", default="weighted_ensemble",
                   help="Nome sottocartella in evaluation_outputs/<run-name>/.")
    p.add_argument("--selection-split", default="val", choices=["val", "test"],
                   help="Split su cui scegliere i pesi. Usa 'val' per esperimenti corretti.")
    p.add_argument("--target-metric", default="dice_mean_fg",
                   help="Metrica per-soggetto da massimizzare; lo score usa '<metrica>_mean'.")
    p.add_argument("--weight-step", type=float, default=0.1,
                   help="Passo della griglia [w, 1-w] quando ci sono due modelli.")
    p.add_argument("--manual-weights", type=float, nargs="+", default=None,
                   help="Se passato, salta il tuning e usa questi pesi nell'ordine dei checkpoint caricati.")
    p.add_argument("--sw-batch-size", type=int, default=1,
                   help="Numero di finestre sliding-window processate in parallelo. "
                        "Usa 1 su GPU da 16 GB/T4 per evitare OOM con SwinUNETR.")
    p.add_argument("--overlap", type=float, default=0.5,
                   help="Overlap tra finestre sliding-window.")
    p.add_argument("--amp-dtype", default="none", choices=["none", "fp16", "bf16"],
                   help="Autocast solo in inferenza. 'fp16' riduce memoria su T4/V100; "
                        "'bf16' e' adatto ad A100/H100.")
    p.add_argument("--no-postprocessing", dest="postprocessing", action="store_false",
                   help="Disattiva remove_small_components sulla predizione finale.")
    p.set_defaults(postprocessing=True)
    p.add_argument("--eval-min-component-voxels", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.05,
                   help="Soglia di significativita' per Wilcoxon nel confronto test.")
    p.add_argument("--no-export-nifti", dest="export_nifti", action="store_false",
                   help="Non esportare le predizioni NIfTI del test set.")
    p.set_defaults(export_nifti=True)
    return p.parse_args(argv)


def _load_models(
    args: argparse.Namespace,
    device: "torch.device",
    roi: Tuple[int, int, int],
) -> tuple[list["nn.Module"], list[str]]:
    from src.models3d import build_model_3d
    from src.train_3d import load_checkpoint

    models: list["nn.Module"] = []
    arch_names: list[str] = []
    for arch, ckpt_path in (("segresnet", args.segresnet_ckpt), ("swinunetr", args.swinunetr_ckpt)):
        if not ckpt_path:
            continue
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"checkpoint non trovato per {arch}: {ckpt_path}")
        model = build_model_3d(arch, in_channels=4, num_classes=args.num_classes, roi=roi).to(device)
        load_checkpoint(ckpt_path, model, device=device)
        model.eval()
        models.append(model)
        arch_names.append(arch)
        print(f"  caricato {arch}: {ckpt_path}")

    if not models:
        raise ValueError("serve almeno un checkpoint tra --segresnet-ckpt e --swinunetr-ckpt.")
    return models, arch_names


def _metrics_for_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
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


def evaluate_weight_candidates_on_split(
    models: Sequence["nn.Module"],
    data_dir: str,
    device: "torch.device",
    roi: Tuple[int, int, int],
    candidate_weights: Sequence[Sequence[float]],
    num_classes: int,
    apply_postprocessing: bool,
    min_component_voxels: int,
    target_metric: str,
    sw_batch_size: int,
    overlap: float,
    amp_dtype: str,
) -> tuple[list[dict], dict]:
    """Valuta la griglia pesi su uno split, riusando le probabilita' per soggetto.

    Per ogni soggetto esegue l'inferenza di ciascun modello una sola volta,
    poi prova tutti i candidati sulla fusione delle probabilita'. Questo evita
    di ripetere la sliding-window 3D per ogni peso della griglia.
    """
    from src.ensemble_3d import average_probabilities
    from src.eval_3d import get_subject_ids, predict_probs_3d, remove_small_components, summarize_metrics

    candidates = [normalize_weights(w, expected_len=len(models)) for w in candidate_weights]
    per_candidate: list[dict[str, Dict[str, float]]] = [dict() for _ in candidates]
    subject_ids = get_subject_ids(data_dir)
    amp_context = _autocast_context(device, amp_dtype)

    print(f"Selezione pesi su {data_dir} ({len(subject_ids)} soggetti, {len(candidates)} candidati).")
    timer = ProgressTimer(len(subject_ids))
    for i, subject_id in enumerate(subject_ids):
        probs_list = []
        gt = None
        for model in models:
            with amp_context():
                probs, gt_i = predict_probs_3d(
                    model, data_dir, subject_id, device, roi=roi, num_classes=num_classes,
                    sw_batch_size=sw_batch_size, overlap=overlap,
                )
            probs_list.append(probs)
            gt = gt_i
            _empty_cuda_cache(device)

        assert gt is not None
        for cand_idx, weights in enumerate(candidates):
            fused = average_probabilities(probs_list, weights=weights)
            pred_raw = fused.argmax(dim=0).numpy().astype(np.int16)
            pred = pred_raw
            if apply_postprocessing:
                pred = remove_small_components(
                    pred_raw, num_classes=num_classes, min_voxels=min_component_voxels,
                )
            per_candidate[cand_idx][subject_id] = _metrics_for_prediction(pred, gt, num_classes)

        print(f"  [{i+1}/{len(subject_ids)}] {subject_id}  {timer.update(i + 1)}")

    results: list[dict] = []
    score_key = f"{target_metric}_mean"
    for weights, per_subject in zip(candidates, per_candidate):
        summary = summarize_metrics(per_subject)
        results.append(
            {
                "weights": weights,
                "score_key": score_key,
                "score": summary.get(score_key, float("nan")),
                "summary": summary,
            }
        )

    finite_results = [r for r in results if not np.isnan(r["score"])]
    if not finite_results:
        raise ValueError(f"nessun candidato ha prodotto uno score valido per {score_key}.")
    best = max(finite_results, key=lambda r: r["score"])
    return results, best


def evaluate_weighted_ensemble_on_split(
    models: Sequence["nn.Module"],
    data_dir: str,
    device: "torch.device",
    roi: Tuple[int, int, int],
    weights: Sequence[float],
    num_classes: int,
    apply_postprocessing: bool,
    min_component_voxels: int,
    sw_batch_size: int,
    overlap: float,
    amp_dtype: str,
    export_nifti_dir: Optional[str] = None,
    raw_data_dir: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    from src.ensemble_3d import predict_volume_3d_ensemble
    from src.eval_3d import get_subject_ids, load_subject_affine, save_prediction_nifti

    if export_nifti_dir is not None and raw_data_dir is None:
        raise ValueError("raw_data_dir e' richiesto quando export_nifti_dir e' fornito.")

    norm_weights = normalize_weights(weights, expected_len=len(models))
    subject_ids = get_subject_ids(data_dir)
    per_subject: Dict[str, Dict[str, float]] = {}
    amp_context = _autocast_context(device, amp_dtype)

    print(f"Valutazione pesata su {data_dir} ({len(subject_ids)} soggetti), weights={norm_weights}.")
    timer = ProgressTimer(len(subject_ids))
    for i, subject_id in enumerate(subject_ids):
        with amp_context():
            pred, _pred_raw, gt = predict_volume_3d_ensemble(
                models, data_dir, subject_id, device, roi=roi, num_classes=num_classes,
                sw_batch_size=sw_batch_size, overlap=overlap,
                apply_postprocessing=apply_postprocessing,
                min_component_voxels=min_component_voxels,
                weights=norm_weights,
            )
        _empty_cuda_cache(device)
        per_subject[subject_id] = _metrics_for_prediction(pred, gt, num_classes)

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


def _print_class_table(label: str, summary: dict) -> None:
    print(f"\n--- {label} ---")
    for cls in FG_CLASSES:
        d_mean = summary.get(f"dice_{cls}_mean", float("nan"))
        d_std = summary.get(f"dice_{cls}_std", float("nan"))
        h_mean = summary.get(f"hd95_{cls}_mean", float("nan"))
        h_std = summary.get(f"hd95_{cls}_std", float("nan"))
        marker = "  <-- CC" if cls == "CC" else ""
        print(f"  {cls:4s}  dice={d_mean:.4f}+/-{d_std:.4f}   hd95={h_mean:6.2f}+/-{h_std:5.2f}{marker}")
    print(f"  {'mean_fg':4s}  dice={summary.get('dice_mean_fg_mean', float('nan')):.4f}+/-"
          f"{summary.get('dice_mean_fg_std', float('nan')):.4f}   "
          f"hd95={summary.get('hd95_mean_fg_mean', float('nan')):6.2f}+/-"
          f"{summary.get('hd95_mean_fg_std', float('nan')):5.2f}")


def _candidate_weights(args: argparse.Namespace, n_models: int) -> list[list[float]]:
    if args.manual_weights is not None:
        return [normalize_weights(args.manual_weights, expected_len=n_models)]
    if n_models == 1:
        return [[1.0]]
    if n_models != 2:
        raise ValueError("il tuning automatico via --weight-step e' implementato per due modelli.")
    return two_model_weight_grid(args.weight_step)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.selection_split == "test" and args.manual_weights is None:
        print("[warn] stai selezionando i pesi sul test set. Per un report corretto usa --selection-split val.")

    import torch

    from src.eval_3d import summarize_metrics
    from src.ensemble_3d import compare_ensemble_vs_best_single, ensemble_acceptance_verdict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roi = tuple(args.roi)
    print(f"PyTorch {torch.__version__} | device={device}")

    try:
        models, arch_names = _load_models(args, device, roi)
        candidates = _candidate_weights(args, len(models))
    except Exception as exc:
        print(f"[ERRORE] {exc}")
        return 1

    print(f"\nEnsemble pesato di {len(models)} modelli: {'+'.join(arch_names)}")
    print(f"Candidati: {candidates}")

    out_dir = os.path.join(args.eval_out_root, args.run_name, args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.manual_weights is None:
        selection_dir = os.path.join(args.data_root, args.selection_split)
        grid_results, best = evaluate_weight_candidates_on_split(
            models, selection_dir, device, roi=roi, candidate_weights=candidates,
            num_classes=args.num_classes,
            apply_postprocessing=args.postprocessing,
            min_component_voxels=args.eval_min_component_voxels,
            target_metric=args.target_metric,
            sw_batch_size=args.sw_batch_size,
            overlap=args.overlap,
            amp_dtype=args.amp_dtype,
        )
        best_weights = best["weights"]
        with open(os.path.join(out_dir, "val_weight_search.json"), "w") as f:
            json.dump(
                {
                    "selection_split": args.selection_split,
                    "target_metric": args.target_metric,
                    "best": best,
                    "candidates": grid_results,
                },
                f,
                indent=2,
            )
        print(f"\nMigliori pesi su {args.selection_split}: {best_weights} "
              f"({best['score_key']}={best['score']:.4f})")
    else:
        best_weights = candidates[0]
        print(f"\nUso pesi manuali: {best_weights}")

    test_dir = os.path.join(args.data_root, "test")
    nifti_dir = os.path.join(out_dir, "nifti_predictions") if args.export_nifti else None
    per_subject_test = evaluate_weighted_ensemble_on_split(
        models, test_dir, device, roi=roi, weights=best_weights,
        num_classes=args.num_classes,
        apply_postprocessing=args.postprocessing,
        min_component_voxels=args.eval_min_component_voxels,
        sw_batch_size=args.sw_batch_size,
        overlap=args.overlap,
        amp_dtype=args.amp_dtype,
        export_nifti_dir=nifti_dir,
        raw_data_dir=test_dir if nifti_dir is not None else None,
    )
    test_summary = summarize_metrics(per_subject_test)

    with open(os.path.join(out_dir, "test_3d_metrics.json"), "w") as f:
        json.dump({"weights": best_weights, "per_subject": per_subject_test, "summary": test_summary}, f, indent=2)
    print(f"  [eval] risultati ensemble pesato -> {out_dir}")

    single_results = {}
    for arch in ("segresnet", "swinunetr"):
        data = _load_single_model_metrics(args.eval_out_root, args.run_name, arch, args.loss)
        if data is not None:
            single_results[arch] = data

    print(f"\n{'='*70}\n  CONFRONTO TEST — ensemble pesato\n{'='*70}")
    for arch, data in single_results.items():
        _print_class_table(f"{arch} / {args.loss}", data["summary"])
    _print_class_table(f"{args.out_name} ({'+'.join(arch_names)})", test_summary)

    if single_results:
        best_arch = max(
            single_results, key=lambda a: single_results[a]["summary"].get("dice_mean_fg_mean", float("-inf"))
        )
        comparison = compare_ensemble_vs_best_single(
            per_subject_test, single_results[best_arch]["per_subject"], metric_key="dice_mean_fg",
        )
        verdict = ensemble_acceptance_verdict(comparison, alpha=args.alpha)
        with open(os.path.join(out_dir, "ensemble_comparison.json"), "w") as f:
            json.dump(
                {"best_single_arch": best_arch, "weights": best_weights, "verdict": verdict},
                f,
                indent=2,
            )
        verdict_str = "ACCETTATO" if verdict["accepted"] else "NON accettato"
        print(f"\nMiglior singolo: {best_arch}")
        print(f"Wilcoxon p={comparison['p_value']:.4f}, mean_diff={comparison['mean_diff']:+.4f}")
        print(f"Verdetto: ensemble pesato {verdict_str}")
    else:
        print("\n[warn] metriche single-model mancanti: confronto statistico saltato.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
