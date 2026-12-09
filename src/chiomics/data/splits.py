"""Stratified splits shared by the neural models and the external references.

Indices are positions in the labelled sample array; ``make_dataloaders`` maps them
to absolute rows.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def labeled_outer_folds(
    y: np.ndarray,
    n_folds: int,
    partition_seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return ``[(trainval_pos, test_pos), ...]`` into the labeled array.

    When ``n_folds == 1`` (smoke), returns a single stratified train/test split
    with test fraction ``1/5`` so helpers stay aligned with 5-fold conventions.
    """
    y_arr = np.asarray(y).reshape(-1)
    if y_arr.size < 2:
        raise ValueError("Need at least two labeled samples for CV")
    counts = np.bincount(y_arr.astype(int))
    counts = counts[counts > 0]
    if int(n_folds) <= 1:
        unique, cls_counts = np.unique(y_arr.astype(int), return_counts=True)
        can_stratify = len(unique) > 1 and bool(np.all(cls_counts >= 2))
        positions = np.arange(y_arr.size, dtype=int)
        trainval, test = train_test_split(
            positions,
            test_size=0.2,
            stratify=y_arr.astype(int) if can_stratify else None,
            random_state=int(partition_seed),
        )
        return [(np.asarray(trainval, dtype=int), np.asarray(test, dtype=int))]
    n_splits = min(int(n_folds), int(np.min(counts)))
    if n_splits < 2:
        raise RuntimeError("Not enough samples per class for stratified CV")
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=int(partition_seed)
    )
    dummy = np.zeros((y_arr.size, 1), dtype=float)
    return [
        (np.asarray(tr, dtype=int), np.asarray(te, dtype=int))
        for tr, te in skf.split(dummy, y_arr.astype(int))
    ]


def train_val_positions(
    trainval_pos: np.ndarray,
    y_labeled: np.ndarray,
    val_ratio: float,
    partition_seed: int,
    fold: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split outer-train positions into train / val (labeled-relative).

    Matches ``make_dataloaders``: ``random_state = partition_seed + fold``.
    """
    trainval_pos = np.asarray(trainval_pos, dtype=int)
    y_tv = np.asarray(y_labeled)[trainval_pos]
    unique, counts = np.unique(y_tv, return_counts=True)
    can_stratify = len(unique) > 1 and bool(np.all(counts >= 2))
    train_pos, val_pos = train_test_split(
        trainval_pos,
        test_size=float(val_ratio),
        stratify=y_tv if can_stratify else None,
        random_state=int(partition_seed) + int(fold),
    )
    return np.asarray(train_pos, dtype=int), np.asarray(val_pos, dtype=int)


TRAIN_SUBSAMPLE_MIN_PER_CLASS = 2


def subsample_trainval_positions(
    trainval_pos: np.ndarray,
    y_labeled: np.ndarray,
    frac: float,
    partition_seed: int,
    fold: int,
    min_per_class: int = TRAIN_SUBSAMPLE_MIN_PER_CLASS,
) -> np.ndarray:
    """Stratified, nested subsample of one outer-train fold (labeled positions).

    The outer test fold is untouched, so the evaluation set is identical
    across fractions. Each class keeps ``round(frac * n_c)`` positions, floored
    at ``min(min_per_class, n_c)`` so rare classes survive and the inner
    train/val split can still stratify. Per class the order is one fixed
    permutation seeded by ``(partition_seed, fold)``, so smaller fractions are
    subsets of larger ones (nested ladder).
    """
    frac = float(frac)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"train subsample fraction must be in (0, 1], got {frac}")
    trainval_pos = np.asarray(trainval_pos, dtype=int)
    if frac >= 1.0:
        return trainval_pos
    y_tv = np.asarray(y_labeled).reshape(-1)[trainval_pos].astype(int)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(partition_seed), int(fold), 0x5B5A])
    )
    keep: List[np.ndarray] = []
    for cls in np.unique(y_tv):
        pos_c = trainval_pos[y_tv == cls]
        n_c = int(pos_c.size)
        k_c = min(n_c, max(min(int(min_per_class), n_c), int(round(frac * n_c))))
        keep.append(pos_c[rng.permutation(n_c)[:k_c]])
    return np.sort(np.concatenate(keep)).astype(int)


def neural_matched_fit_test_folds(
    y: np.ndarray,
    n_folds: int,
    partition_seed: int,
    val_ratio: float = 0.25,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Outer folds with fit indices = neural train-only (exclude inner val).

    Returns ``[(fit_pos, test_pos), ...]`` for baselines so training N matches
    the neural SGD train set under the same partition seed.
    """
    folds = labeled_outer_folds(y, n_folds=n_folds, partition_seed=partition_seed)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold_idx, (trainval_pos, test_pos) in enumerate(folds):
        fit_pos, _val_pos = train_val_positions(
            trainval_pos,
            y,
            val_ratio=val_ratio,
            partition_seed=partition_seed,
            fold=fold_idx,
        )
        out.append((fit_pos, test_pos))
    return out
