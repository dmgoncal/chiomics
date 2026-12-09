"""MOFA+ unsupervised latent-factor reference.

Requires the ``mofapy2`` package. When unavailable, ``fit_mofa`` raises
``ImportError`` with install instructions.

MOFA+ is fitted on the training fold only, after the neural models' fold
preprocessing; test samples are mapped into factor space by a ridge map from the
concatenated omics to the training factors.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chiomics.baselines.prep import fold_preprocessed_omics, labeled_indices_and_y
from chiomics.data.splits import neural_matched_fit_test_folds

logger = logging.getLogger(__name__)


def fit_mofa_factors(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    n_factors: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Fit MOFA+ and return the factor matrix ``[n_samples, n_factors]``."""
    try:
        from mofapy2.run.entry_point import entry_point
    except ImportError as exc:
        raise ImportError(
            "MOFA+ baseline requires mofapy2. Install with: pip install mofapy2"
        ) from exc

    # mofapy2 wants data[view][group] matrices shaped (samples, features).
    views = [data[mod].to_numpy(dtype=float) for mod in layers]

    ent = entry_point()
    ent.set_data_options(scale_views=True)
    sample_names = list(data[layers[0]].index.astype(str))
    ent.set_data_matrix(
        [[v] for v in views],
        likelihoods=["gaussian"] * len(layers),
        samples_names=[sample_names],
    )
    ent.set_model_options(factors=int(n_factors), spikeslab_weights=True)
    # API uses ``iter`` (not ``maxiter``) in mofapy2>=0.7.
    ent.set_train_options(
        seed=int(seed),
        convergence_mode="fast",
        iter=200,
        verbose=False,
        quiet=True,
    )
    ent.build()
    ent.run()
    model = ent.model
    # Stacked expectation matrix is (n_samples, n_factors).
    z_node = model.nodes["Z"]
    z = np.asarray(z_node.getExpectations()["E"], dtype=float)
    n = len(sample_names)
    if z.ndim != 2:
        raise RuntimeError(f"Unexpected MOFA Z ndim={z.ndim}, shape={z.shape}")
    if z.shape[0] == n:
        pass
    elif z.shape[1] == n:
        z = z.T
    else:
        raise RuntimeError(
            f"MOFA Z shape {z.shape} does not match n_samples={n}"
        )
    return z


def _concat_views(
    prep: Mapping[str, pd.DataFrame],
    layers: Sequence[str],
    row_idx: np.ndarray,
) -> np.ndarray:
    mats = [
        np.nan_to_num(prep[mod].iloc[row_idx].to_numpy(dtype=float), nan=0.0)
        for mod in layers
    ]
    return np.concatenate(mats, axis=1)


def evaluate_mofa_probe(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
    model_seed: Optional[int] = None,
    n_factors: int = 10,
    max_features_per_omic: int = 0,
    fold_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    val_ratio: float = 0.25,
) -> List[Dict[str, Any]]:
    """MOFA+ factors -> logistic probe under stratified CV.

    Per fold: neural fold preprocessing on the fit indices, MOFA+ on that subset,
    test factors from a ridge map of the concatenated omics.
    """
    labeled_idx, y = labeled_indices_and_y(data)
    init_seed = int(model_seed) if model_seed is not None else int(seed)
    if fold_splits is None:
        try:
            fold_splits = neural_matched_fit_test_folds(
                y, n_folds=n_folds, partition_seed=int(seed), val_ratio=float(val_ratio)
            )
        except RuntimeError:
            return []
    rows: List[Dict[str, Any]] = []

    for fold_idx, (tr, te) in enumerate(fold_splits):
        tr = np.asarray(tr, dtype=int)
        te = np.asarray(te, dtype=int)
        try:
            prep = fold_preprocessed_omics(
                data,
                layers,
                labeled_idx=labeled_idx,
                train_pos=tr,
                max_features_per_omic=max_features_per_omic,
            )
            train_idx_full = labeled_idx[tr]
            test_idx_full = labeled_idx[te]
            train_views = {
                mod: prep[mod].iloc[train_idx_full] for mod in layers
            }
            z_train = fit_mofa_factors(
                train_views, layers, n_factors=n_factors, seed=init_seed
            )
            x_tr = _concat_views(prep, layers, train_idx_full)
            x_te = _concat_views(prep, layers, test_idx_full)
            # Linear OOS map into the train-fit factor space.
            mapper = make_pipeline(
                StandardScaler(),
                Ridge(alpha=1.0),
            )
            mapper.fit(x_tr, z_train)
            z_te = np.asarray(mapper.predict(x_te), dtype=float)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MOFA+ fold %s failed: %s", fold_idx, exc)
            rows.append(
                {
                    "arm": "mofa",
                    "fold": fold_idx,
                    "seed": int(seed),
                    "model_seed": init_seed,
                    "partition_seed": int(seed),
                    "metric": "error",
                    "value": 1.0,
                    "n": 0,
                }
            )
            continue

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=init_seed),
        )
        clf.fit(z_train, y[tr])
        proba = clf.predict_proba(z_te)
        metrics = {
            "accuracy": float(accuracy_score(y[te], proba.argmax(axis=1))),
            "macro_f1": float(
                f1_score(y[te], proba.argmax(axis=1), average="macro", zero_division=0)
            ),
        }
        try:
            metrics["auc"] = float(
                roc_auc_score(y[te], proba, multi_class="ovr", average="macro")
                if proba.shape[1] > 2
                else roc_auc_score(y[te], proba[:, 1])
            )
        except ValueError:
            metrics["auc"] = float("nan")
        for metric, value in metrics.items():
            rows.append(
                {
                    "arm": "mofa",
                    "fold": fold_idx,
                    "seed": int(seed),
                    "model_seed": init_seed,
                    "partition_seed": int(seed),
                    "metric": metric,
                    "value": value,
                    "n": int(len(te)),
                }
            )
    return rows
