#!/usr/bin/env python3
"""Train and evaluate the factorized decoder.

By default, patients of ``--cohorts`` are split into train, validation and test,
and the model is scored on held-out patients. With ``--transfer-eval-cohort``,
every patient of that cohort is also scored without refitting.

  python -m experiments.glyco.decoder.fit --cohorts pdac
  python -m experiments.glyco.decoder.fit --cohorts pdac --transfer-eval-cohort ov
"""

import json
import logging
import os
import time


import numpy as np
import torch

from experiments.glyco.decoder.config import parse_train_args
from experiments.glyco.decoder.prepare import default_cache_path
from chiomics.common.constants import ensure_parent_dir
from experiments.glyco.decoder.train import (
    GlycoTrainConfig,
    build_glyco_training_bundle,
    evaluate_glyco_model,
    finalize_context_for_fold,
    rows_for_samples,
    save_glyco_checkpoint,
    split_samples,
    summarize_training_history,
    train_glyco_model,
)

logger = logging.getLogger(__name__)


def load_or_build_bundle(args):
    cache_path = args.cache_path or default_cache_path(args.cohorts, args.tissue)
    all_cohorts = list(args.cohorts)
    if args.transfer_eval_cohort and args.transfer_eval_cohort not in all_cohorts:
        all_cohorts = all_cohorts + [args.transfer_eval_cohort]
        # Gate 2 needs its own bundle (the transfer cohort's context/vocab
        # must be included), so do not reuse a cache built for Gate 1 only.
        cache_path = args.cache_path or default_cache_path(all_cohorts, args.tissue)

    if os.path.exists(cache_path):
        logger.info("Loading cached bundle from %s", cache_path)
        return torch.load(cache_path, weights_only=False)

    logger.info("No cache at %s; building bundle from raw files.", cache_path)
    cohort_tissue_pairs = [(c, args.tissue) for c in all_cohorts]
    bundle = build_glyco_training_bundle(
        cohort_tissue_pairs=cohort_tissue_pairs,
        context_modalities=args.context_modalities,
        min_observed_for_centering=args.min_observed_for_centering,
        data_dir=args.data_dir,
    )
    ensure_parent_dir(cache_path)
    torch.save(bundle, cache_path)
    return bundle


def build_splits(bundle, args):
    """Gate 1 split, with an optional Gate 2 transfer cohort carved out
    entirely (never contributes to train or val)."""
    train_idx, val_idx, test_idx = split_samples(
        bundle, test_size=args.test_size, val_size=args.val_size, seed=args.seed
    )
    transfer_idx = np.array([], dtype=int)
    if args.transfer_eval_cohort:
        cohorts = bundle.table.sample_table["cohort"].to_numpy()
        is_transfer = cohorts == args.transfer_eval_cohort
        transfer_idx = np.where(is_transfer)[0]
        keep = ~is_transfer
        train_idx = train_idx[keep[train_idx]]
        val_idx = val_idx[keep[val_idx]]
        test_idx = test_idx[keep[test_idx]]
    return train_idx, val_idx, test_idx, transfer_idx


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_train_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    bundle = load_or_build_bundle(args)
    train_idx, val_idx, test_idx, transfer_idx = build_splits(bundle, args)
    logger.info(
        "Split sizes: train=%d val=%d test=%d transfer=%d",
        len(train_idx), len(val_idx), len(test_idx), len(transfer_idx),
    )
    finalize_context_for_fold(bundle, train_idx)
    logger.info(
        "Fold-fit context modalities and dims: %s",
        list(zip(bundle.context_modalities, [x.shape[1] for x in bundle.context_x])),
    )

    cfg = GlycoTrainConfig(
        z_dim=args.z_dim,
        site_embed_dim=args.site_embed_dim,
        glycan_embed_dim=args.glycan_embed_dim,
        bilinear_rank=args.bilinear_rank,
        decoder_hidden_dim=args.decoder_hidden_dim,
        context_variational=args.context_variational,
        context_reduction=args.context_reduction,
        context_dropout=args.context_dropout,
        context_layer_dropout=args.context_layer_dropout,
        latent_dropout=args.latent_dropout,
        fusion_type=args.fusion_type,
        decoder_dropout=args.decoder_dropout,
        reconstruct_context=args.reconstruct_context,
        context_constant_bottleneck=args.context_constant_bottleneck,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stop_patience=args.early_stop_patience,
        grad_clip_norm=args.grad_clip_norm,
        detection_weight=args.detection_weight,
        value_weight=0.0 if args.detection_only else args.value_weight,
        detection_only=args.detection_only,
        context_recon_weight=args.context_recon_weight,
        domain_adversary_weight=args.domain_adversary_weight,
        value_loss_type=args.value_loss_type,
        kl_free_bits=args.kl_free_bits,
        divergence_target_weight=args.divergence_target_weight,
        divergence_warmup_start=args.divergence_warmup_start,
        divergence_warmup_epochs=args.divergence_warmup_epochs,
        divergence_schedule_type=args.divergence_schedule_type,
        checkpoint_metric=args.checkpoint_metric,
        use_site_glycan_mean_prior=args.use_site_glycan_mean_prior,
        ablate_context=args.ablate_context,
        ablate_gene_abundance=args.ablate_gene_abundance,
        seed=args.seed,
    )

    t0 = time.time()
    model, history = train_glyco_model(bundle, cfg, device, train_idx, val_idx)
    train_time = time.time() - t0

    results = {
        "run_name": args.run_name or f"glyco_{'-'.join(args.cohorts)}_{int(time.time())}",
        "cohorts": args.cohorts,
        "transfer_eval_cohort": args.transfer_eval_cohort,
        "context_modalities": args.context_modalities,
        "train_time_sec": train_time,
        "n_epochs_run": len(history["train"]),
        "checkpoint_metric": cfg.checkpoint_metric,
        "detection_only": cfg.detection_only,
        "ablate_context": cfg.ablate_context,
        "ablate_gene_abundance": cfg.ablate_gene_abundance,
        "use_site_glycan_mean_prior": cfg.use_site_glycan_mean_prior,
        "fusion_type": cfg.fusion_type,
        "learning_rate": cfg.learning_rate,
        "detection_weight": cfg.detection_weight,
        "value_weight": cfg.value_weight,
        "context_recon_weight": cfg.context_recon_weight,
        "seed": cfg.seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "history_summary": summarize_training_history(history),
    }

    test_rows = np.where(rows_for_samples(bundle.table, test_idx))[0]
    results["test"] = evaluate_glyco_model(
        model, bundle, test_rows, device,
        ablate_context=cfg.ablate_context,
        ablate_gene_abundance=cfg.ablate_gene_abundance,
    )
    logger.info("Gate 1 test metrics: %s", results["test"])

    if len(transfer_idx) > 0:
        transfer_rows = np.where(rows_for_samples(bundle.table, transfer_idx))[0]
        results["transfer"] = evaluate_glyco_model(
            model, bundle, transfer_rows, device,
            ablate_context=cfg.ablate_context,
            ablate_gene_abundance=cfg.ablate_gene_abundance,
        )
        logger.info("Gate 2 transfer (%s) metrics: %s", args.transfer_eval_cohort, results["transfer"])

    os.makedirs(args.results_dir, exist_ok=True)
    results_path = os.path.join(args.results_dir, f"{results['run_name']}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Wrote results to %s", results_path)

    model_config = {
        "context_input_dims": [x.shape[1] for x in bundle.context_x],
        "z_dim": cfg.z_dim,
        "site_feature_dim": bundle.site_features.shape[1],
        "glycan_feature_dim": bundle.glycan_features.shape[1],
        "n_cohorts": bundle.n_cohorts,
        "site_embed_dim": cfg.site_embed_dim,
        "glycan_embed_dim": cfg.glycan_embed_dim,
        "bilinear_rank": cfg.bilinear_rank,
        "decoder_hidden_dim": cfg.decoder_hidden_dim,
        "context_variational": cfg.context_variational,
        "context_reduction": cfg.context_reduction,
        "context_dropout": cfg.context_dropout,
        "context_layer_dropout": cfg.context_layer_dropout,
        "latent_dropout": cfg.latent_dropout,
        "fusion_type": cfg.fusion_type,
        "decoder_dropout": cfg.decoder_dropout,
        "reconstruct_context": cfg.reconstruct_context,
        "context_constant_bottleneck": cfg.context_constant_bottleneck,
        "use_site_glycan_mean_prior": cfg.use_site_glycan_mean_prior,
    }
    model_path = os.path.join(args.results_dir, f"{results['run_name']}_model.pt")
    save_glyco_checkpoint(model, model_config, model_path)
    logger.info("Model checkpoint saved to %s", model_path)


if __name__ == "__main__":
    main()
