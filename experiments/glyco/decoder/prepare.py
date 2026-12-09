#!/usr/bin/env python3
"""Parse the glycosylation and context matrices and cache the training bundle.

  python -m experiments.glyco.decoder.prepare --cohorts pdac ov
"""

import logging
import os


import torch

from experiments.glyco.decoder.config import parse_prepare_data_args
from chiomics.common.constants import ensure_parent_dir
from experiments.glyco.decoder.config import GLYCO_CACHE_DIR
from experiments.glyco.decoder.train import build_glyco_training_bundle

logger = logging.getLogger(__name__)


def default_cache_path(cohorts, tissue) -> str:
    name = f"bundle_{'-'.join(sorted(cohorts))}_{tissue}.pt"
    return os.path.join(GLYCO_CACHE_DIR, name)


def summarize_bundle(bundle) -> None:
    table = bundle.table
    print(f"Samples: {table.n_samples()}  Sites: {table.n_sites()}  Glycans: {table.n_glycans()}")
    print(f"Total (sample, site, glycan) cells: {len(table)}")
    print(f"Detected cells: {int(table.detected.sum())} ({table.detected.mean() * 100:.1f}%)")
    print(f"Usable (centered) cells: {int(table.usable_mask().sum())}")
    print("Cohort -> id:", bundle.cohort_to_id)
    # Raw context is cached; filtering and scaling are fitted on the training
    # split later (finalize_context_for_fold).
    raw_dims = [
        (m, bundle.context_raw[m].shape[1])
        for m in bundle.context_modalities
        if m in bundle.context_raw
    ]
    print("Raw context modalities and dims (fold-fit at train time):", raw_dims)
    per_cohort = table.sample_table["cohort"].value_counts()
    print("Samples per cohort:\n", per_cohort.to_string())


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_prepare_data_args(argv)

    cohort_tissue_pairs = [(c, args.tissue) for c in args.cohorts]
    bundle = build_glyco_training_bundle(
        cohort_tissue_pairs=cohort_tissue_pairs,
        context_modalities=args.context_modalities,
        min_observed_for_centering=args.min_observed_for_centering,
        data_dir=args.data_dir,
    )

    summarize_bundle(bundle)

    cache_path = args.cache_path or default_cache_path(args.cohorts, args.tissue)
    ensure_parent_dir(cache_path)
    torch.save(bundle, cache_path)
    print(f"\nSaved bundle to {cache_path}")


if __name__ == "__main__":
    main()
