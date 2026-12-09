#!/usr/bin/env python3
"""Shuffled-context null for a trained detection model.

Loads a checkpoint written by ``fit``, rebuilds its patient split, and scores
detection with each patient's context replaced by another patient's.

  python -m experiments.glyco.decoder.shuffle --run-name detect_full_gate1 --n-shuffles 20 --cohorts pdac
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time


import numpy as np
import torch

from experiments.glyco.decoder.config import add_data_args
from experiments.glyco.decoder.fit import build_splits, load_or_build_bundle
from experiments.glyco.decoder.config import GLYCO_RESULTS_DIR
from chiomics.common.utils import str2bool
from experiments.glyco.decoder.train import (
    evaluate_glyco_model,
    finalize_context_for_fold,
    fit_site_glycan_mean_prior,
    load_glyco_checkpoint,
    rows_for_samples,
)

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Shuffled-context null for a trained detection model."
    )
    add_data_args(parser)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default=GLYCO_RESULTS_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-shuffles", type=int, default=20)
    parser.add_argument(
        "--eval-group",
        type=str,
        default="test",
        choices=["test", "transfer"],
        help="Which patient group to shuffle within (Gate 1 test or Gate 2 transfer).",
    )
    parser.add_argument(
        "--transfer-eval-cohort", type=str, default=None,
        help="Must match the fit run if scoring the transfer group.",
    )
    parser.add_argument("--ablate-context", type=str2bool, default=False)
    parser.add_argument("--ablate-gene-abundance", type=str2bool, default=False)
    parser.add_argument(
        "--use-site-glycan-mean-prior", type=str2bool, default=False,
        help="Must match the fit run that produced the checkpoint.",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Override checkpoint path (default: <results-dir>/<run-name>_model.pt).",
    )
    return parser.parse_args(argv)


def _build_context_sample_map(
    n_samples: int,
    eval_sample_idx: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Identity map everywhere except a permutation within ``eval_sample_idx``."""
    mapping = np.arange(n_samples, dtype=np.int64)
    if len(eval_sample_idx) == 0:
        return mapping
    perm = eval_sample_idx.copy()
    rng.shuffle(perm)
    mapping[eval_sample_idx] = perm
    return mapping


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = args.model_path or os.path.join(args.results_dir, f"{args.run_name}_model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No checkpoint at {model_path}")

    results_json_path = os.path.join(args.results_dir, f"{args.run_name}.json")
    saved_results = {}
    if os.path.exists(results_json_path):
        with open(results_json_path) as f:
            saved_results = json.load(f)
        # Prefer split/seed metadata written by fit so the shuffle null
        # uses the exact same patient split as the reported test metrics.
        if "seed" in saved_results:
            args.seed = int(saved_results["seed"])
        if "test_size" in saved_results:
            args.test_size = float(saved_results["test_size"])
        if "val_size" in saved_results:
            args.val_size = float(saved_results["val_size"])
        if saved_results.get("transfer_eval_cohort") and args.transfer_eval_cohort is None:
            args.transfer_eval_cohort = saved_results["transfer_eval_cohort"]
        if "ablate_context" in saved_results:
            args.ablate_context = bool(saved_results["ablate_context"])
        if "ablate_gene_abundance" in saved_results:
            args.ablate_gene_abundance = bool(saved_results["ablate_gene_abundance"])
        if "use_site_glycan_mean_prior" in saved_results:
            args.use_site_glycan_mean_prior = bool(saved_results["use_site_glycan_mean_prior"])
        if "cohorts" in saved_results:
            args.cohorts = list(saved_results["cohorts"])
        if "context_modalities" in saved_results:
            args.context_modalities = list(saved_results["context_modalities"])

    logger.info("Loading checkpoint from %s", model_path)
    model, model_config = load_glyco_checkpoint(model_path, map_location=str(device))
    model = model.to(device)
    model.eval()

    bundle = load_or_build_bundle(args)
    train_idx, val_idx, test_idx, transfer_idx = build_splits(bundle, args)
    finalize_context_for_fold(bundle, train_idx)

    if args.use_site_glycan_mean_prior or model_config.get("use_site_glycan_mean_prior"):
        prior = fit_site_glycan_mean_prior(bundle.table, train_idx)
        bundle.site_glycan_mean_prior = torch.from_numpy(prior)
    bundle = bundle.to(device)

    if args.eval_group == "transfer":
        if len(transfer_idx) == 0:
            raise ValueError(
                "eval-group=transfer but transfer_idx is empty; "
                "pass --transfer-eval-cohort matching the fit run."
            )
        eval_sample_idx = transfer_idx
        group_key = "transfer"
    else:
        eval_sample_idx = test_idx
        group_key = "test"

    eval_rows = np.where(rows_for_samples(bundle.table, eval_sample_idx))[0]
    logger.info(
        "Shuffle null on %s: %d patients, %d rows (n_shuffles=%d)",
        group_key, len(eval_sample_idx), len(eval_rows), args.n_shuffles,
    )

    t0 = time.time()
    real_metrics = evaluate_glyco_model(
        model, bundle, eval_rows, device,
        ablate_context=args.ablate_context,
        ablate_gene_abundance=args.ablate_gene_abundance,
    )
    logger.info("Real %s metrics: %s", group_key, real_metrics)

    # Identity map must reproduce real metrics (sanity check).
    identity_map = np.arange(bundle.table.n_samples(), dtype=np.int64)
    identity_metrics = evaluate_glyco_model(
        model, bundle, eval_rows, device,
        ablate_context=args.ablate_context,
        ablate_gene_abundance=args.ablate_gene_abundance,
        context_sample_map=identity_map,
    )
    for key in ("detection_auc", "detection_ap"):
        if key in real_metrics and key in identity_metrics:
            if abs(real_metrics[key] - identity_metrics[key]) > 1e-6:
                logger.warning(
                    "Identity context_sample_map mismatch on %s: real=%.6f identity=%.6f",
                    key, real_metrics[key], identity_metrics[key],
                )

    rng = np.random.default_rng(args.seed + 17)
    shuffled_aucs, shuffled_aps = [], []
    for i in range(args.n_shuffles):
        cmap = _build_context_sample_map(bundle.table.n_samples(), eval_sample_idx, rng)
        # Ensure the map actually permutes when possible.
        if len(eval_sample_idx) > 1 and np.array_equal(cmap[eval_sample_idx], eval_sample_idx):
            cmap = _build_context_sample_map(bundle.table.n_samples(), eval_sample_idx, rng)
        m = evaluate_glyco_model(
            model, bundle, eval_rows, device,
            ablate_context=args.ablate_context,
            ablate_gene_abundance=args.ablate_gene_abundance,
            context_sample_map=cmap,
        )
        shuffled_aucs.append(m.get("detection_auc", float("nan")))
        shuffled_aps.append(m.get("detection_ap", float("nan")))
        logger.info(
            "shuffle %d/%d: auc=%.4f ap=%.4f",
            i + 1, args.n_shuffles,
            shuffled_aucs[-1], shuffled_aps[-1],
        )

    real_auc = real_metrics.get("detection_auc", float("nan"))
    real_ap = real_metrics.get("detection_ap", float("nan"))
    auc_arr = np.asarray(shuffled_aucs, dtype=np.float64)
    ap_arr = np.asarray(shuffled_aps, dtype=np.float64)
    # Empirical one-sided p: P(shuffled >= real). Add 1 for continuity correction.
    p_auc = float((1 + np.sum(auc_arr >= real_auc)) / (1 + len(auc_arr))) if np.isfinite(real_auc) else float("nan")
    p_ap = float((1 + np.sum(ap_arr >= real_ap)) / (1 + len(ap_arr))) if np.isfinite(real_ap) else float("nan")

    out = {
        "run_name": args.run_name,
        "eval_group": group_key,
        "n_shuffles": args.n_shuffles,
        "seed": args.seed,
        "n_eval_patients": int(len(eval_sample_idx)),
        "n_eval_rows": int(len(eval_rows)),
        "real": {
            "detection_auc": real_auc,
            "detection_ap": real_ap,
        },
        "identity_check": {
            "detection_auc": identity_metrics.get("detection_auc"),
            "detection_ap": identity_metrics.get("detection_ap"),
        },
        "shuffled": {
            "detection_auc_mean": float(np.nanmean(auc_arr)),
            "detection_auc_std": float(np.nanstd(auc_arr)),
            "detection_ap_mean": float(np.nanmean(ap_arr)),
            "detection_ap_std": float(np.nanstd(ap_arr)),
            "detection_auc_values": shuffled_aucs,
            "detection_ap_values": shuffled_aps,
        },
        "p_value": {
            "detection_auc": p_auc,
            "detection_ap": p_ap,
        },
        "saved_run_test": saved_results.get("test"),
        "saved_run_transfer": saved_results.get("transfer"),
        "elapsed_sec": time.time() - t0,
    }

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, f"{args.run_name}_context_shuffle.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    logger.info("Wrote %s", out_path)
    logger.info(
        "Null summary: real AUC=%.4f vs shuffle %.4f±%.4f (p=%.4f); "
        "real AP=%.4f vs shuffle %.4f±%.4f (p=%.4f)",
        real_auc, out["shuffled"]["detection_auc_mean"], out["shuffled"]["detection_auc_std"], p_auc,
        real_ap, out["shuffled"]["detection_ap_mean"], out["shuffled"]["detection_ap_std"], p_ap,
    )


if __name__ == "__main__":
    main()
