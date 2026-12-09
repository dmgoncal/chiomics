"""Fold preprocessing for the external references, identical to the neural models'."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from chiomics.data.utils import preprocess_omics_for_fold


def labeled_indices_and_y(
    data: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (row indices into aligned frames, integer labels) for non-NaN targets."""
    y_full = np.asarray(data["target"])
    mask = pd.notna(y_full)
    labeled_idx = np.flatnonzero(mask)
    y = y_full[mask].astype(int)
    return labeled_idx, y


def fold_preprocessed_blocks(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    labeled_idx: np.ndarray,
    train_pos: np.ndarray,
    max_features_per_omic: int = 0,
) -> List[np.ndarray]:
    """Train-fold ``preprocess_omics_for_fold``, then stack labeled sample blocks.

    ``train_pos`` indexes into the labeled sample set (as from StratifiedKFold).
    Returns one ``[n_labeled, n_features_m]`` array per modality, row-aligned with
    the labeled label vector.
    """
    train_idx_full = labeled_idx[np.asarray(train_pos, dtype=int)]
    prep = preprocess_omics_for_fold(
        dict(data),
        list(layers),
        train_idx_full,
        max_features_per_omic=int(max_features_per_omic or 0),
    )
    blocks: List[np.ndarray] = []
    for mod in layers:
        mat = np.nan_to_num(prep[mod].to_numpy(dtype=float), nan=0.0)
        blocks.append(mat[labeled_idx])
    return blocks


def fold_preprocessed_omics(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    labeled_idx: np.ndarray,
    train_pos: np.ndarray,
    max_features_per_omic: int = 0,
) -> Dict[str, pd.DataFrame]:
    """Like ``fold_preprocessed_blocks`` but keep full-index DataFrames (for MOFA)."""
    train_idx_full = labeled_idx[np.asarray(train_pos, dtype=int)]
    return preprocess_omics_for_fold(
        dict(data),
        list(layers),
        train_idx_full,
        max_features_per_omic=int(max_features_per_omic or 0),
    )
