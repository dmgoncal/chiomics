#!/usr/bin/env python3
"""Classical check for relative abundance.

Ridge and gradient boosting map [context principal components, site features,
glycan features] to the within-site centred value on the patient split used by
``fit``, and are compared with the (site, glycan) mean and zero references.

  python -m experiments.glyco.decoder.sanity --cohorts pdac
"""

from __future__ import annotations

import json
import logging
import os
import time


import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experiments.glyco.decoder.config import add_data_args
from experiments.glyco.decoder.prepare import default_cache_path
from chiomics.common.constants import ensure_parent_dir
from experiments.glyco.decoder.config import GLYCO_RESULTS_DIR
from experiments.glyco.decoder.baselines import (
    evaluate_predictions,
    per_site_glycan_mean_baseline,
    zero_baseline,
)
from experiments.glyco.decoder.train import (
    finalize_context_for_fold,
    rows_for_samples,
    split_samples,
)

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Classical check for relative abundance on held-out patients."
    )
    add_data_args(parser)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--context-pca-dims",
        type=int,
        default=64,
        help="PCA dims for concatenated multi-omics context (fit on train patients).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=250_000,
        help="Subsample usable training cells (for speed). 0 = use all.",
    )
    parser.add_argument("--run-name", type=str, default="pdac_gate1_sanity")
    parser.add_argument("--results-dir", type=str, default=GLYCO_RESULTS_DIR)
    return parser.parse_args(argv)


def _load_bundle(args):
    import torch

    cache_path = args.cache_path or default_cache_path(args.cohorts, args.tissue)
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"No cache at {cache_path}. Run experiments.glyco.decoder.prepare first."
        )
    logger.info("Loading cached bundle from %s", cache_path)
    return torch.load(cache_path, weights_only=False)


def _patient_context_matrix(bundle) -> np.ndarray:
    """Concatenate fold-fit context modalities into [n_samples, sum_dims]."""
    parts = [x.detach().cpu().numpy() for x in bundle.context_x]
    if not parts:
        raise ValueError("Bundle has no finalized context modalities.")
    return np.concatenate(parts, axis=1).astype(np.float32)


def _build_design(
    bundle,
    row_indices: np.ndarray,
    context_pca: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rows × [context_pca, site_features, glycan_features] + targets."""
    table = bundle.table
    site_feat = bundle.site_features.detach().cpu().numpy()
    glycan_feat = bundle.glycan_features.detach().cpu().numpy()
    sample_idx = table.sample_idx[row_indices]
    site_idx = table.site_idx[row_indices]
    glycan_idx = table.glycan_idx[row_indices]
    x = np.concatenate(
        [
            context_pca[sample_idx],
            site_feat[site_idx],
            glycan_feat[glycan_idx],
        ],
        axis=1,
    ).astype(np.float32)
    y = table.value[row_indices].astype(np.float32)
    return x, y


def _usable_rows_for(bundle, sample_idx: np.ndarray) -> np.ndarray:
    mask = rows_for_samples(bundle.table, sample_idx) & bundle.table.usable_mask()
    return np.where(mask)[0]


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    bundle = _load_bundle(args)
    train_idx, val_idx, test_idx = split_samples(
        bundle, test_size=args.test_size, val_size=args.val_size, seed=args.seed
    )
    # Held-out patients only; no transfer cohort.
    finalize_context_for_fold(bundle, train_idx)
    logger.info(
        "Split sizes: train=%d val=%d test=%d; context dims=%s",
        len(train_idx), len(val_idx), len(test_idx),
        [x.shape[1] for x in bundle.context_x],
    )

    context_full = _patient_context_matrix(bundle)
    n_pca = min(args.context_pca_dims, context_full.shape[1], len(train_idx) - 1)
    pca = PCA(n_components=n_pca, random_state=args.seed)
    pca.fit(context_full[train_idx])
    context_pca = pca.transform(context_full).astype(np.float32)
    logger.info(
        "Context PCA: %d -> %d dims (%.1f%% variance retained)",
        context_full.shape[1], n_pca, 100.0 * float(pca.explained_variance_ratio_.sum()),
    )

    train_rows = _usable_rows_for(bundle, train_idx)
    val_rows = _usable_rows_for(bundle, val_idx)
    test_rows = _usable_rows_for(bundle, test_idx)
    if args.max_train_rows and len(train_rows) > args.max_train_rows:
        train_rows = rng.choice(train_rows, size=args.max_train_rows, replace=False)
        train_rows.sort()
        logger.info("Subsampled train usable rows to %d", len(train_rows))

    x_train, y_train = _build_design(bundle, train_rows, context_pca)
    x_val, y_val = _build_design(bundle, val_rows, context_pca)
    x_test, y_test = _build_design(bundle, test_rows, context_pca)
    logger.info(
        "Design shapes: train=%s val=%s test=%s",
        x_train.shape, x_val.shape, x_test.shape,
    )

    # Baselines on the same test usable rows (mask over full table).
    test_mask = np.zeros(len(bundle.table), dtype=bool)
    test_mask[test_rows] = True
    # Train-only view of the table for the (site, glycan) mean reference.
    class _TrainOnlyTable:
        """Thin view so baseline only sees train patients' usable cells."""

        def __init__(self, table, keep_samples):
            self._t = table
            self._keep = np.zeros(table.n_samples(), dtype=bool)
            self._keep[keep_samples] = True

        def n_glycans(self):
            return self._t.n_glycans()

        def usable_mask(self):
            return self._t.usable_mask() & self._keep[self._t.sample_idx]

        @property
        def site_idx(self):
            return self._t.site_idx

        @property
        def glycan_idx(self):
            return self._t.glycan_idx

        @property
        def value(self):
            return self._t.value

        def __len__(self):
            return len(self._t)

    train_view = _TrainOnlyTable(bundle.table, train_idx)
    mean_pred = per_site_glycan_mean_baseline(train_view, bundle.table, eval_mask=test_mask)
    zero_pred = zero_baseline(bundle.table, mask=test_mask)
    baseline_metrics = {
        "zero_aka_protein_only": evaluate_predictions(zero_pred, y_test).as_dict(),
        "per_site_glycan_mean": evaluate_predictions(mean_pred, y_test).as_dict(),
    }

    models = {
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=args.seed)),
            ]
        ),
        "hist_gbm": HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.05,
            max_iter=200,
            random_state=args.seed,
        ),
    }

    # Also: context-blind model (site+glycan features only) — should approach
    # the population mean if features can relearn the fixed effect.
    site_glycan_only_slice = slice(n_pca, None)

    results = {
        "run_name": args.run_name,
        "cohorts": args.cohorts,
        "context_modalities": list(bundle.context_modalities),
        "context_pca_dims": n_pca,
        "context_pca_variance_retained": float(pca.explained_variance_ratio_.sum()),
        "n_train_patients": int(len(train_idx)),
        "n_test_patients": int(len(test_idx)),
        "n_train_rows": int(len(train_rows)),
        "n_test_rows": int(len(test_rows)),
        "baselines": baseline_metrics,
        "models": {},
    }

    t0 = time.time()
    for name, model in models.items():
        logger.info("Fitting %s ...", name)
        model.fit(x_train, y_train)
        pred_val = model.predict(x_val)
        pred_test = model.predict(x_test)
        results["models"][name] = {
            "val": evaluate_predictions(pred_val, y_val).as_dict(),
            "test": evaluate_predictions(pred_test, y_test).as_dict(),
        }
        logger.info(
            "%s test R²=%.4f MSE=%.4f (baseline mean R²=%.4f)",
            name,
            results["models"][name]["test"]["r2"],
            results["models"][name]["test"]["mse"],
            baseline_metrics["per_site_glycan_mean"]["r2"],
        )

    # Site+glycan-only Ridge: can features alone relearn the mean baseline?
    ridge_sg = Pipeline(
        [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=args.seed))]
    )
    ridge_sg.fit(x_train[:, site_glycan_only_slice], y_train)
    pred_sg = ridge_sg.predict(x_test[:, site_glycan_only_slice])
    results["models"]["ridge_site_glycan_only"] = {
        "test": evaluate_predictions(pred_sg, y_test).as_dict(),
    }
    logger.info(
        "ridge_site_glycan_only test R²=%.4f (no patient context)",
        results["models"]["ridge_site_glycan_only"]["test"]["r2"],
    )

    # Residual R² of (y - mean_pred) explained by the context-aware ridge.
    resid_target = y_test - mean_pred
    # Recompute residual metrics from the fitted ridge predictions.
    ridge_model = models["ridge"]
    resid_pred = ridge_model.predict(x_test) - mean_pred
    results["residual_over_mean_baseline"] = {
        "ridge": evaluate_predictions(resid_pred, resid_target).as_dict(),
    }
    results["elapsed_sec"] = time.time() - t0

    mean_r2 = baseline_metrics["per_site_glycan_mean"]["r2"]
    best_model_r2 = max(m["test"]["r2"] for m in results["models"].values() if "test" in m)
    results["verdict"] = {
        "per_site_glycan_mean_r2": mean_r2,
        "best_sklearn_r2": best_model_r2,
        "beats_mean_baseline": bool(best_model_r2 > mean_r2 + 0.01),
        "interpretation": (
            "sklearn recovers patient-conditioned signal above the population "
            "mean reference."
            if best_model_r2 > mean_r2 + 0.01
            else "sklearn does not beat the population mean reference."
        ),
    }
    logger.info("Verdict: %s", results["verdict"]["interpretation"])

    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.results_dir, f"{args.run_name}.json")
    ensure_parent_dir(out_path)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
