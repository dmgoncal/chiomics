#!/usr/bin/env python3
"""Score the references on the patient split used by ``fit``.

  python -m experiments.glyco.decoder.references --cohorts pdac --run-name pdac_gate1
"""

import json
import logging
import os
import time


import copy
import numpy as np

from experiments.glyco.decoder.config import parse_baseline_args
from experiments.glyco.decoder.fit import build_splits, load_or_build_bundle
from experiments.glyco.decoder.baselines import (
    evaluate_classification_predictions,
    evaluate_predictions,
    glycan_prevalence_detection_baseline,
    knn_context_baseline,
    low_rank_svd_baseline,
    pair_prevalence_detection_baseline,
    per_site_glycan_mean_baseline,
    site_prevalence_detection_baseline,
    zero_baseline,
)
from experiments.glyco.decoder.train import finalize_context_for_fold, rows_for_samples

logger = logging.getLogger(__name__)


def _train_only_table(table, train_row_mask):
    """A shallow copy of ``table`` whose ``value`` array has non-train rows
    hidden as NaN, so population-mean-style baselines cannot see test data."""
    train_table = copy.copy(table)
    train_table.value = np.where(train_row_mask, table.value, np.nan)
    return train_table


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_baseline_args(argv)

    bundle = load_or_build_bundle(args)
    train_idx, val_idx, test_idx, transfer_idx = build_splits(bundle, args)
    # Same train-only fit as ``fit`` so knn_context uses comparable features.
    finalize_context_for_fold(bundle, train_idx)
    table = bundle.table

    train_row_mask = rows_for_samples(table, np.concatenate([train_idx, val_idx]))
    train_table = _train_only_table(table, train_row_mask)

    eval_groups = {"test": test_idx}
    if len(transfer_idx) > 0:
        eval_groups["transfer"] = transfer_idx

    results = {
        "run_name": args.run_name or f"glyco_baselines_{int(time.time())}",
        "baselines": {},
        "detection": {},
    }

    for group_name, sample_idx in eval_groups.items():
        eval_mask = table.usable_mask() & rows_for_samples(table, sample_idx)
        target = table.value[eval_mask]
        group_results = {}

        t0 = time.time()
        pred = zero_baseline(table, mask=eval_mask)
        group_results["zero_aka_protein_only"] = evaluate_predictions(pred, target).as_dict()

        pred = per_site_glycan_mean_baseline(train_table, table, eval_mask=eval_mask)
        group_results["per_site_glycan_mean"] = evaluate_predictions(pred, target).as_dict()

        holdout_mask = ~train_row_mask & eval_mask
        pred = low_rank_svd_baseline(
            table, holdout_mask, n_components=args.svd_components
        )
        group_results["low_rank_svd"] = evaluate_predictions(pred, target).as_dict()

        # kNN-in-context baseline uses the fused molecular-state latent as a
        # cheap context proxy: mean of the (zero-filled) context tensors.
        # Independent of a trained decoder checkpoint.
        context_concat = np.concatenate([x.numpy() for x in bundle.context_x], axis=1)
        train_sample_idx = np.concatenate([train_idx, val_idx])
        pred = knn_context_baseline(
            train_table, table,
            train_context=context_concat[train_sample_idx],
            eval_context=context_concat[sample_idx],
            k=args.knn_k, eval_mask=eval_mask,
            train_sample_ids=train_sample_idx,
            eval_sample_ids=sample_idx,
        )
        group_results["knn_context"] = evaluate_predictions(pred, target).as_dict()

        logger.info("[%s] value baseline results (%.1fs): %s", group_name, time.time() - t0, group_results)
        results["baselines"][group_name] = group_results

        # Detection baselines: all candidate cells for these patients (MNAR grid).
        det_mask = rows_for_samples(table, sample_idx)
        det_labels = table.detected[det_mask]
        det_results = {}
        t1 = time.time()
        for name, fn in (
            ("pair_prevalence", pair_prevalence_detection_baseline),
            ("site_prevalence", site_prevalence_detection_baseline),
            ("glycan_prevalence", glycan_prevalence_detection_baseline),
        ):
            probs = fn(table, table, eval_mask=det_mask, train_mask=train_row_mask)
            det_results[name] = evaluate_classification_predictions(probs, det_labels).as_dict()
        logger.info("[%s] detection baseline results (%.1fs): %s", group_name, time.time() - t1, det_results)
        results["detection"][group_name] = det_results

    os.makedirs(args.results_dir, exist_ok=True)
    results_path = os.path.join(args.results_dir, f"{results['run_name']}_baselines.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Wrote baseline results to %s", results_path)


if __name__ == "__main__":
    main()
