"""Survival reference: fit-fold PCA + ridge Cox.

Uses the neural models' fold preprocessing, feature cap and fit/test indices. The ridge penalty is chosen by inner 3-fold
c-index on the fit set only; test patients are never seen before scoring.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chiomics.baselines.prep import fold_preprocessed_blocks, labeled_indices_and_y
from chiomics.learning.evaluate import concordance_index

COX_RIDGE_LAMBDAS: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
COX_RIDGE_N_PCS = 64


def cox_ridge_fit(
    x: np.ndarray, t: np.ndarray, e: np.ndarray, lam: float
) -> np.ndarray:
    """L2-penalised Cox partial likelihood (Breslow ties) by L-BFGS."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(-np.asarray(t, dtype=float), kind="mergesort")
    x, e = x[order], np.asarray(e, dtype=float)[order]
    n_ev = max(float(e.sum()), 1.0)

    def objective(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = x @ beta
        m = eta.max()
        w = np.exp(eta - m)
        cw = np.cumsum(w)
        cwx = np.cumsum(w[:, None] * x, axis=0)
        loglik = np.sum(e * (eta - (np.log(cw) + m)))
        grad = (e[:, None] * (x - cwx / cw[:, None])).sum(axis=0)
        return -loglik / n_ev + 0.5 * lam * beta @ beta, -grad / n_ev + lam * beta

    res = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    return res.x


def evaluate_cox_ridge(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    times: Sequence[float],
    fold_splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    seed: int,
    model_seed: Optional[int] = None,
    max_features_per_omic: int = 0,
    n_pcs: int = COX_RIDGE_N_PCS,
    lambdas: Sequence[float] = COX_RIDGE_LAMBDAS,
) -> List[Dict[str, Any]]:
    """Test-fold Harrell c-index of PCA(``n_pcs``) + ridge Cox per fold.

    ``data["target"]`` is the event indicator; ``times`` is row-aligned with the
    data frames. ``fold_splits`` index the labelled rows (neural fit/test).
    Missing omic blocks are zero after fit-fold standardisation (mean imputation).
    """
    labeled_idx, events = labeled_indices_and_y(data)
    t_all = np.asarray(times, dtype=float)[labeled_idx]
    init_seed = int(model_seed) if model_seed is not None else int(seed)
    rows: List[Dict[str, Any]] = []
    for fold_idx, (fit, te) in enumerate(fold_splits):
        fit = np.asarray(fit, dtype=int)
        te = np.asarray(te, dtype=int)
        blocks = fold_preprocessed_blocks(
            data,
            layers,
            labeled_idx=labeled_idx,
            train_pos=fit,
            max_features_per_omic=max_features_per_omic,
        )
        x = np.concatenate(blocks, axis=1)
        k = int(min(n_pcs, len(fit) - 1, x.shape[1]))
        prep = make_pipeline(
            StandardScaler(),
            PCA(n_components=k, random_state=init_seed),
            StandardScaler(),
        )
        z_fit = prep.fit_transform(x[fit])
        z_te = prep.transform(x[te])
        t_fit, e_fit = t_all[fit], events[fit]
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=init_seed)
        scores: Dict[float, float] = {}
        for lam in lambdas:
            cs = []
            for a, b in inner.split(z_fit, e_fit):
                beta = cox_ridge_fit(z_fit[a], t_fit[a], e_fit[a], float(lam))
                cs.append(concordance_index(t_fit[b], z_fit[b] @ beta, e_fit[b]))
            scores[float(lam)] = float(np.nanmean(cs))
        best = max(scores, key=lambda lam: (scores[lam], lam))
        beta = cox_ridge_fit(z_fit, t_fit, e_fit, best)
        cindex = concordance_index(t_all[te], z_te @ beta, events[te])
        for metric, value in (("cindex", float(cindex)), ("ridge_lambda", best)):
            rows.append(
                {
                    "arm": "pca_cox_ridge",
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
