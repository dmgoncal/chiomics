"""Lookup and classical references for the factorized decoder.

The value target is centred within each site, so a model that knows only the
protein abundance predicts zero for every glycoform: ``zero_baseline`` is the
protein-only reference. For detection, the training-set prevalence of each
(site, glycan) pair (``pair_prevalence_detection_baseline``) is the reference a
model must beat to show more than stable missingness patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.glyco.decoder.data import GlycoLongTable


@dataclass
class BaselineMetrics:
    mse: float
    mae: float
    r2: float
    n: int

    def as_dict(self) -> Dict[str, float]:
        return {"mse": self.mse, "mae": self.mae, "r2": self.r2, "n": self.n}


@dataclass
class ClassificationBaselineMetrics:
    auc: float
    ap: float
    n: int

    def as_dict(self) -> Dict[str, float]:
        return {"auc": self.auc, "ap": self.ap, "n": self.n}


def evaluate_predictions(pred: np.ndarray, target: np.ndarray) -> BaselineMetrics:
    """Shared metric computation so baselines and the deep model are scored
    identically. NaNs in either array are dropped prior to scoring."""
    valid = ~(np.isnan(pred) | np.isnan(target))
    pred, target = pred[valid], target[valid]
    n = int(valid.sum())
    if n == 0:
        return BaselineMetrics(mse=float("nan"), mae=float("nan"), r2=float("nan"), n=0)
    resid = pred - target
    mse = float(np.mean(resid ** 2))
    mae = float(np.mean(np.abs(resid)))
    var = float(np.var(target))
    r2 = float(1.0 - mse / var) if var > 0 else float("nan")
    return BaselineMetrics(mse=mse, mae=mae, r2=r2, n=n)


def evaluate_classification_predictions(
    probs: np.ndarray,
    labels: np.ndarray,
) -> ClassificationBaselineMetrics:
    """Shared AUC/AP scoring for detection baselines and the deep model."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n = int(len(labels))
    if n == 0 or labels.sum() == 0 or labels.sum() == n:
        return ClassificationBaselineMetrics(auc=float("nan"), ap=float("nan"), n=n)
    return ClassificationBaselineMetrics(
        auc=float(roc_auc_score(labels, probs)),
        ap=float(average_precision_score(labels, probs)),
        n=n,
    )


def zero_baseline(table: GlycoLongTable, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Predict a centered value of zero everywhere.

    Equivalent to "protein abundance fully explains glycopeptide abundance,
    with no site-specific glycoform regulation" -- the null hypothesis this
    entire project is testing. See module docstring.
    """
    rows = mask if mask is not None else np.ones(len(table), dtype=bool)
    return np.zeros(int(rows.sum()), dtype=np.float32)


def per_site_glycan_mean_baseline(
    train_table: GlycoLongTable,
    eval_table: GlycoLongTable,
    eval_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict the population mean centered value for each (site, glycan),
    estimated on ``train_table`` and applied regardless of the evaluation
    sample's own molecular state.

    Captures "this glycoform is generically over/under-represented at this
    site across patients" without using any per-patient signal -- the
    minimum bar any context-aware model must clear. Falls back to 0 for
    (site, glycan) pairs never observed in training (matching
    ``zero_baseline``, since no population estimate is available).
    """
    train_usable = train_table.usable_mask()
    key = train_table.site_idx[train_usable].astype(np.int64) * (train_table.n_glycans() + 1) + \
        train_table.glycan_idx[train_usable].astype(np.int64)
    values = train_table.value[train_usable]

    order = np.argsort(key)
    key_sorted, values_sorted = key[order], values[order]
    unique_keys, start_idx, counts = np.unique(key_sorted, return_index=True, return_counts=True)
    sums = np.add.reduceat(values_sorted, start_idx)
    means = sums / counts
    mean_lookup = dict(zip(unique_keys.tolist(), means.tolist()))

    eval_rows = eval_mask if eval_mask is not None else np.ones(len(eval_table), dtype=bool)
    eval_key = eval_table.site_idx[eval_rows].astype(np.int64) * (train_table.n_glycans() + 1) + \
        eval_table.glycan_idx[eval_rows].astype(np.int64)
    return np.array(
        [mean_lookup.get(k, 0.0) for k in eval_key], dtype=np.float32
    )


def _train_detection_rate(
    train_table: GlycoLongTable,
    train_mask: Optional[np.ndarray] = None,
) -> float:
    """Global detection rate over train candidate cells (fallback for unseen keys)."""
    if train_mask is None:
        train_mask = np.ones(len(train_table), dtype=bool)
    detected = train_table.detected[train_mask]
    if len(detected) == 0:
        return 0.0
    return float(detected.mean())


def pair_prevalence_detection_baseline(
    train_table: GlycoLongTable,
    eval_table: GlycoLongTable,
    eval_mask: Optional[np.ndarray] = None,
    train_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict train-fold detection rate per (site, glycan).

    Scored over *every* candidate cell (not just usable/centered ones).
    Unseen pairs fall back to the global train detection rate. If a neural
    detection model matches this lookup table, AUC/AP mostly reflects stable
    missingness patterns.
    """
    if train_mask is None:
        train_mask = np.ones(len(train_table), dtype=bool)
    n_glycans = train_table.n_glycans()
    key = (
        train_table.site_idx[train_mask].astype(np.int64) * (n_glycans + 1)
        + train_table.glycan_idx[train_mask].astype(np.int64)
    )
    detected = train_table.detected[train_mask].astype(np.float64)
    order = np.argsort(key)
    key_sorted, det_sorted = key[order], detected[order]
    unique_keys, start_idx, counts = np.unique(key_sorted, return_index=True, return_counts=True)
    sums = np.add.reduceat(det_sorted, start_idx)
    rates = sums / counts
    rate_lookup = dict(zip(unique_keys.tolist(), rates.tolist()))
    global_rate = _train_detection_rate(train_table, train_mask)

    eval_rows = eval_mask if eval_mask is not None else np.ones(len(eval_table), dtype=bool)
    eval_key = (
        eval_table.site_idx[eval_rows].astype(np.int64) * (n_glycans + 1)
        + eval_table.glycan_idx[eval_rows].astype(np.int64)
    )
    return np.array(
        [rate_lookup.get(int(k), global_rate) for k in eval_key], dtype=np.float32
    )


def site_prevalence_detection_baseline(
    train_table: GlycoLongTable,
    eval_table: GlycoLongTable,
    eval_mask: Optional[np.ndarray] = None,
    train_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict train-fold detection rate per site (marginal over glycans)."""
    if train_mask is None:
        train_mask = np.ones(len(train_table), dtype=bool)
    site = train_table.site_idx[train_mask].astype(np.int64)
    detected = train_table.detected[train_mask].astype(np.float64)
    order = np.argsort(site)
    site_sorted, det_sorted = site[order], detected[order]
    unique_sites, start_idx, counts = np.unique(site_sorted, return_index=True, return_counts=True)
    rates = np.add.reduceat(det_sorted, start_idx) / counts
    rate_lookup = dict(zip(unique_sites.tolist(), rates.tolist()))
    global_rate = _train_detection_rate(train_table, train_mask)

    eval_rows = eval_mask if eval_mask is not None else np.ones(len(eval_table), dtype=bool)
    eval_site = eval_table.site_idx[eval_rows].astype(np.int64)
    return np.array(
        [rate_lookup.get(int(s), global_rate) for s in eval_site], dtype=np.float32
    )


def glycan_prevalence_detection_baseline(
    train_table: GlycoLongTable,
    eval_table: GlycoLongTable,
    eval_mask: Optional[np.ndarray] = None,
    train_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict train-fold detection rate per glycan (marginal over sites)."""
    if train_mask is None:
        train_mask = np.ones(len(train_table), dtype=bool)
    glycan = train_table.glycan_idx[train_mask].astype(np.int64)
    detected = train_table.detected[train_mask].astype(np.float64)
    order = np.argsort(glycan)
    glycan_sorted, det_sorted = glycan[order], detected[order]
    unique_glycans, start_idx, counts = np.unique(
        glycan_sorted, return_index=True, return_counts=True
    )
    rates = np.add.reduceat(det_sorted, start_idx) / counts
    rate_lookup = dict(zip(unique_glycans.tolist(), rates.tolist()))
    global_rate = _train_detection_rate(train_table, train_mask)

    eval_rows = eval_mask if eval_mask is not None else np.ones(len(eval_table), dtype=bool)
    eval_glycan = eval_table.glycan_idx[eval_rows].astype(np.int64)
    return np.array(
        [rate_lookup.get(int(g), global_rate) for g in eval_glycan], dtype=np.float32
    )


def knn_context_baseline(
    train_table: GlycoLongTable,
    eval_table: GlycoLongTable,
    train_context: np.ndarray,
    eval_context: np.ndarray,
    k: int = 5,
    eval_mask: Optional[np.ndarray] = None,
    train_sample_ids: Optional[np.ndarray] = None,
    eval_sample_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict via k nearest training patients (in context feature space,
    e.g. z-scored multi-omics) who have the same (site, glycan) observed,
    averaging their centered values.

    ``train_context`` / ``eval_context`` may be a subset of samples (e.g.
    only the training split). ``train_sample_ids`` / ``eval_sample_ids`` are
    the *global* sample indices (into ``train_table`` / ``eval_table``,
    typically the same merged table) that each context row corresponds to,
    in order; when omitted, the context is assumed to be row-aligned to the
    full ``*_table.sample_table`` (i.e. ``ids = arange(n_samples)``).
    """
    from sklearn.neighbors import NearestNeighbors

    if train_sample_ids is None:
        train_sample_ids = np.arange(train_context.shape[0])
    if eval_sample_ids is None:
        eval_sample_ids = np.arange(eval_context.shape[0])
    if train_context.shape[0] != len(train_sample_ids):
        raise ValueError("train_context rows must match len(train_sample_ids)")
    if eval_context.shape[0] != len(eval_sample_ids):
        raise ValueError("eval_context rows must match len(eval_sample_ids)")

    nn = NearestNeighbors(n_neighbors=min(k, train_context.shape[0]))
    nn.fit(train_context)
    _, neighbor_local_idx = nn.kneighbors(eval_context)  # [n_eval_ctx_rows, k], local positions into train_context

    train_usable = train_table.usable_mask()
    lookup: Dict[tuple, dict] = {}
    for s, si, gi, v in zip(
        train_table.sample_idx[train_usable],
        train_table.site_idx[train_usable],
        train_table.glycan_idx[train_usable],
        train_table.value[train_usable],
    ):
        lookup.setdefault((int(si), int(gi)), {})[int(s)] = float(v)

    # Map each evaluation ROW's global sample id to its position within
    # eval_context, so we can look up which train-context neighbors apply.
    eval_global_to_local = {int(gid): pos for pos, gid in enumerate(eval_sample_ids)}

    eval_rows = eval_mask if eval_mask is not None else np.ones(len(eval_table), dtype=bool)
    preds = np.full(int(eval_rows.sum()), np.nan, dtype=np.float32)
    eval_sample_idx = eval_table.sample_idx[eval_rows]
    eval_site_idx = eval_table.site_idx[eval_rows]
    eval_glycan_idx = eval_table.glycan_idx[eval_rows]

    for row, (s, si, gi) in enumerate(zip(eval_sample_idx, eval_site_idx, eval_glycan_idx)):
        candidates = lookup.get((int(si), int(gi)))
        if not candidates:
            preds[row] = 0.0  # no training support at all for this (site, glycan): fall back to zero
            continue
        local_pos = eval_global_to_local.get(int(s))
        if local_pos is None:
            preds[row] = 0.0
            continue
        neighbor_local = neighbor_local_idx[local_pos]
        neighbor_global = train_sample_ids[neighbor_local]
        vals = [candidates[n] for n in neighbor_global.tolist() if n in candidates]
        preds[row] = float(np.mean(vals)) if vals else 0.0
    return preds


def low_rank_svd_baseline(
    table: GlycoLongTable,
    holdout_mask: np.ndarray,
    n_components: int = 10,
    n_iter: int = 15,
) -> np.ndarray:
    """Iterative low-rank (soft-impute style) matrix completion restricted to
    the sites x glycans matrix actually observed in ``table``.

    It cannot score an unseen site, glycan or cohort, because there is no
    matrix to complete for them. It is a reference for unseen (site, glycan)
    combinations only.
    """
    n_samples, n_sites, n_glycans = table.n_samples(), table.n_sites(), table.n_glycans()
    flat_col = table.site_idx.astype(np.int64) * n_glycans + table.glycan_idx.astype(np.int64)

    matrix = np.full((n_samples, n_sites * n_glycans), np.nan, dtype=np.float32)
    usable = table.usable_mask() & ~holdout_mask
    matrix[table.sample_idx[usable], flat_col[usable]] = table.value[usable]

    col_present = np.isfinite(matrix).any(axis=0)
    dense_cols = np.where(col_present)[0]
    if len(dense_cols) == 0:
        return np.zeros(int(holdout_mask.sum()), dtype=np.float32)
    sub = matrix[:, dense_cols]
    col_mean = np.nanmean(sub, axis=0)
    col_mean = np.nan_to_num(col_mean, nan=0.0)
    filled = np.where(np.isnan(sub), col_mean[None, :], sub)
    observed_mask = ~np.isnan(sub)

    rank = min(n_components, min(filled.shape) - 1) if min(filled.shape) > 1 else 1
    rank = max(rank, 1)
    for _ in range(n_iter):
        u, s, vt = np.linalg.svd(filled, full_matrices=False)
        approx = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
        filled = np.where(observed_mask, sub, approx)
        filled = np.where(np.isnan(filled), 0.0, filled)

    full_approx = np.zeros((n_samples, n_sites * n_glycans), dtype=np.float32)
    full_approx[:, dense_cols] = filled

    holdout_rows = np.where(holdout_mask)[0]
    return full_approx[table.sample_idx[holdout_rows], flat_col[holdout_rows]]
