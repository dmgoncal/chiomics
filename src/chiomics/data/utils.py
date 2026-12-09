import hashlib
import logging
import random
from collections import OrderedDict
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
import pandas as pd
import os
from typing import Dict, Any, List, Optional, Tuple, Union
from chiomics.common.constants import TCGA_DIR, TRAIN_TEST_SPLIT
from chiomics.common.constants import (
    DEFAULT_NAN_THRESHOLD,
    DEFAULT_VAR_THRESHOLD,
    EXTREME_VALUE_CLIP,
    base_output_dir,
    ensure_parent_dir,
    ensure_writable_dir,
)
import torch
from torch.utils.data import DataLoader, Subset, Dataset
from torch.utils.data.distributed import DistributedSampler
from sklearn.model_selection import train_test_split
import numpy as np

from chiomics.data.clinical_harmonization import (
    discrete_time_horizon_days,
    resolve_tcga_harmonized_target,
)
from chiomics.data.splits import (
    labeled_outer_folds,
    subsample_trainval_positions,
    train_val_positions,
)


logger = logging.getLogger(__name__)


def prefix_sample_index(project, project_idx, index):
    """Apply the canonical multi-project sample ID prefix to a pandas Index."""
    project_prefix = f"{project}::{project_idx}"
    return pd.Index(
        [f"{project_prefix}::{idx}" for idx in index],
        name=index.name,
    )


def _treated_filename(cancer: str, omic: str) -> str:
    return f"{cancer}_{omic}_treated.tsv"


def _treated_cache_paths(cancer: str, omic: str) -> List[str]:
    name = _treated_filename(cancer, omic)
    return [
        os.path.join(TCGA_DIR, name),
        os.path.join(base_output_dir, name),
    ]


def _writable_treated_cache_path(cancer: str, omic: str) -> str:
    return os.path.join(base_output_dir, _treated_filename(cancer, omic))


def get_omic(
    cancer: str = "coadread",
    omic: str = "rnaseq",
    preprocess: bool = True,
    nan_threshold: float = 0.05,
    var_threshold: float = 0.1,
    serialize: bool = True,
    force: bool = False,
) -> pd.DataFrame:
    """
    Retrieves an omics dataset from the cached files for a specified cancer.

    This function allows optional preprocessing of the retrieved omics data.

    Parameters:
    ----------
    cancer : str, optional
        The CPTAC cancer dataset to retrieve (default is "coadread").
    omic : str, optional
        The omics data type to fetch (e.g., "rnaseq").
        Default is "rnaseq".
    preprocess : bool, optional
        Whether to apply preprocessing, including NaN and variance filtering
        (default: True).
    nan_threshold : float, optional
        The threshold for removing features with excessive missing values
        (default: 0.05).
    var_threshold : float, optional
        The threshold for removing low-variance features (default: 0.1).
    serialize : bool, optional
        Whether to serialize the resulting dataset on a csv file
        (default: True).
    force : bool, optional
        Wether to redo the preprocessing of raw files.

    Returns:
    -------
    pd.DataFrame
        A DataFrame containing the requested omics data,
        optionally preprocessed.

    Raises:
    ------
    FileNotFoundError
        If there is no file for the specified cancer type or omics layer.

    """
    treated_paths = _treated_cache_paths(cancer, omic)
    raw_path = os.path.join(TCGA_DIR, f"{cancer}_{omic}.tsv")

    # Return cached preprocessed data only when preprocessing is requested
    if preprocess and not force:
        for treated_path in treated_paths:
            if os.path.isfile(treated_path):
                logger.info(f"Loading preprocessed data from {treated_path}")
                return pd.read_csv(treated_path, index_col=0, sep="\t")

    # Check that the raw data file exists
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"No file matching cancer={cancer} or omic={omic}")

    # Load raw data (samples are on columns)
    logger.info(f"Loading raw data from {raw_path}")
    df = pd.read_csv(raw_path, index_col=0, sep='\t', header=0).T

    # Skip preprocessing for clinical data
    if preprocess and omic != 'clinical':
        logger.info("Preprocessing data...")
        df = preprocess_data(
            df,
            nan_threshold,
            var_threshold_for_omic(omic, var_threshold),
        )

        # Save preprocessed data to the writable output root only.
        if serialize:
            treated_path = _writable_treated_cache_path(cancer, omic)
            if ensure_writable_dir(base_output_dir):
                logger.info(f"Saving preprocessed data to {treated_path}")
                ensure_parent_dir(treated_path)
                df.to_csv(treated_path, sep="\t")
            else:
                logger.warning(
                    "Skipping preprocessed cache write; output root is not writable: %s",
                    base_output_dir,
                )

    return df


MUTATION_OMICS = frozenset({"mutation", "somatic_mutation"})
PTM_OMICS = frozenset({"phosphoproteomics", "acetylproteomics"})
# RPPA (log-ratio, median-centred) and miRNA (log2-like) take the default z-score
# path, without sample centring or an extra log1p.
RPPA_OMICS = frozenset({"rppa"})
MIRNA_OMICS = frozenset({"mirna", "mirnaseq"})
PTM_MIN_NAN_THRESHOLD = 0.3
SUPPORTED_OMIC_LAYERS = frozenset({
    "rnaseq", "scnv", "methylation", "mutation", "somatic_mutation",
    "mirna", "mirnaseq", "rppa",
    "phosphoproteomics", "acetylproteomics", "proteome", "protein",
})


def is_mutation_omic(omic: str) -> bool:
    """Return True for binary somatic-mutation layer names."""
    return str(omic).lower() in MUTATION_OMICS


def is_ptm_omic(omic: str) -> bool:
    """Return True for gene-level phospho/acetyl proteomics layers."""
    return str(omic).lower() in PTM_OMICS


def compute_mutation_class_stats(train_loader, layers) -> dict:
    """Train-fold mutation class balance over finite entries.

    Returns
    -------
    dict with keys:
      ``pos_weight``: n_neg / max(n_pos, 1) for weighted BCE
      ``focal_alpha``: n_neg / max(n_pos + n_neg, 1) = 1 - prevalence
        (positive-class alpha under the RetinaNet parameterization)
      ``n_pos``, ``n_neg``
    """
    dataset = train_loader.dataset
    if isinstance(dataset, Subset):
        indices = list(dataset.indices)
        underlying = dataset.dataset
    else:
        underlying = dataset
        indices = list(range(len(underlying)))

    omics_keys = list(getattr(underlying, "omics_keys", None) or layers)
    mut_idx = next(
        (i for i, name in enumerate(omics_keys) if is_mutation_omic(name)),
        None,
    )
    if mut_idx is None:
        raise ValueError(
            "compute_mutation_class_stats requires a mutation modality in "
            f"omics_keys={omics_keys}."
        )

    mat = underlying.omics_tensors[mut_idx].index_select(
        0, torch.as_tensor(indices, dtype=torch.long)
    )
    finite = torch.isfinite(mat)
    if not bool(finite.any().item()):
        logger.warning(
            "No finite mutation values in train fold; defaulting balanced stats"
        )
        return {"pos_weight": 1.0, "focal_alpha": 0.5, "n_pos": 0.0, "n_neg": 0.0}

    vals = mat[finite]
    n_pos = float((vals > 0.5).sum().item())
    n_neg = float((vals <= 0.5).sum().item())
    total = max(n_pos + n_neg, 1.0)
    return {
        "pos_weight": n_neg / max(n_pos, 1.0),
        "focal_alpha": n_neg / total,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def var_threshold_for_omic(omic: str, default: float = DEFAULT_VAR_THRESHOLD) -> float:
    name = str(omic).lower()
    if name == "methylation":
        return 0.001
    if name == "scnv":
        return 0.01
    # RPPA / miRNA already live on compressed scales; keep a mild floor so
    # near-constant features drop without aggressive pruning.
    if name in RPPA_OMICS or name in MIRNA_OMICS:
        return 0.01
    return default


def _drop_duplicate_feature_columns(
    df: pd.DataFrame, *, context: str, warn: bool = True
) -> pd.DataFrame:
    """Keep the first column when feature labels collide (e.g. TCGA gene symbols)."""
    dup = df.columns.duplicated()
    if not dup.any():
        return df
    n_dup = int(dup.sum())
    if warn:
        logger.warning(
            "Dropping %d duplicate feature columns in %s (keeping first)",
            n_dup,
            context,
        )
    return df.loc[:, ~dup].copy()


def _nanmean_impute_inplace(X: np.ndarray) -> np.ndarray:
    """Column mean-impute ``X`` in place; return the per-column means used."""
    means = np.nanmean(X, axis=0)
    # All-NaN columns are unexpected after missingness filtering; fall back to 0.
    bad = ~np.isfinite(means)
    if bad.any():
        means = means.copy()
        means[bad] = 0.0
    missing = np.isnan(X)
    if missing.any():
        rows, cols = np.where(missing)
        X[rows, cols] = means[cols]
    return means


class OmicPreprocessor:
    """Fit preprocessing statistics on training data and apply to all splits."""

    def __init__(
        self,
        nan_threshold: float = 0.05,
        var_threshold: float = 0.2,
        max_features_per_omic: int = 0,
        sample_median_center: bool = False,
    ):
        self.nan_threshold = nan_threshold
        self.var_threshold = var_threshold
        self.max_features_per_omic = int(max_features_per_omic or 0)
        self.sample_median_center = bool(sample_median_center)
        self._cols_after_nan = None
        self._cols_after_constant = None
        self._impute_means = None
        self._feature_names = None
        self._var_selector = None
        self._scaler = None

    @staticmethod
    def _median_center_rows_inplace(
        X: np.ndarray, row_mask: Optional[np.ndarray] = None
    ) -> None:
        if row_mask is None:
            medians = np.median(X, axis=1, keepdims=True)
            X -= medians
            return
        if not row_mask.any():
            return
        medians = np.median(X[row_mask], axis=1, keepdims=True)
        X[row_mask] = X[row_mask] - medians

    def fit(self, df: pd.DataFrame) -> "OmicPreprocessor":
        initial_shape = df.shape
        logger.debug(f"Fitting preprocessor with shape {initial_shape}")

        # Outer-aligned multi-omic data includes samples that lack this modality
        # (all-NaN rows). Column missingness must be measured only among samples
        # that actually have values for this omic.
        present_mask = df.notna().any(axis=1)
        n_absent = int((~present_mask).sum())
        if n_absent > 0:
            logger.debug(
                "Ignoring %d samples with no observed values for this omic when fitting",
                n_absent,
            )
        if not present_mask.any():
            raise ValueError(
                "No samples with observed values for preprocessing "
                f"(shape={initial_shape})."
            )

        fit_df = df.loc[present_mask]
        # TCGA gene-symbol matrices can repeat labels (e.g. BRCA rnaseq SLC35E2).
        # Duplicate columns break pandas fillna/__setitem__ ("Columns must be same
        # length as key") and make mean/nunique indexing ambiguous — keep first.
        fit_df = _drop_duplicate_feature_columns(fit_df, context="OmicPreprocessor.fit")

        missing_percentage = fit_df.isna().mean()
        cols_to_drop = (missing_percentage > self.nan_threshold).sum()
        if cols_to_drop > 0:
            logger.info(
                f"Dropping {cols_to_drop} columns with >{self.nan_threshold * 100}% missing values"
            )
        self._cols_after_nan = fit_df.columns[
            missing_percentage <= self.nan_threshold
        ].tolist()
        fit_df = fit_df.loc[:, self._cols_after_nan]

        num_cols = fit_df.select_dtypes(include="number").columns.tolist()
        if len(num_cols) == 0:
            if len(self._cols_after_nan) == 0:
                raise ValueError(
                    f"All {initial_shape[1]} columns removed: each exceeds "
                    f"{self.nan_threshold * 100}% missing values among samples "
                    "with observed data for this omic."
                )
            raise ValueError("No numeric columns found for preprocessing.")

        # NumPy hot path: mean-impute / constant drop / clip / top-k without
        # pathological pandas fillna on hundreds of thousands of columns.
        X = fit_df.loc[:, num_cols].to_numpy(dtype=np.float64, copy=True)
        n_missing = int(np.isnan(X).sum())
        if n_missing > 0:
            logger.debug(f"Imputing {n_missing} missing values with column means")
        means = _nanmean_impute_inplace(X)
        self._impute_means = pd.Series(means, index=num_cols)

        variances = np.var(X, axis=0, ddof=0)
        non_constant = variances > 0.0
        n_constant = int((~non_constant).sum())
        if n_constant > 0:
            logger.info(f"Removing {n_constant} constant columns")
        keep_idx = np.flatnonzero(non_constant)
        if keep_idx.size == 0:
            raise ValueError("All features removed as constant after mean imputation.")
        self._cols_after_constant = [num_cols[i] for i in keep_idx]
        X = X[:, keep_idx]

        np.clip(X, -EXTREME_VALUE_CLIP, EXTREME_VALUE_CLIP, out=X)

        if self.sample_median_center:
            self._median_center_rows_inplace(X)

        if (
            self.max_features_per_omic > 0
            and X.shape[1] > self.max_features_per_omic
        ):
            variances = np.var(X, axis=0, ddof=0)
            k = self.max_features_per_omic
            # Preserve original column order among the selected top-k (matches
            # prior DataFrame column iteration over a keep-set).
            top_idx = np.argpartition(variances, -k)[-k:]
            keep_mask = np.zeros(X.shape[1], dtype=bool)
            keep_mask[top_idx] = True
            ordered_idx = np.flatnonzero(keep_mask)
            n_removed = X.shape[1] - ordered_idx.size
            logger.info(
                "Kept top-%d features by train-fold variance (removed %d)",
                self.max_features_per_omic,
                n_removed,
            )
            self._var_selector = None
            self._feature_names = [
                self._cols_after_constant[i] for i in ordered_idx
            ]
            X_filtered = X[:, ordered_idx]
        else:
            self._var_selector = VarianceThreshold(threshold=self.var_threshold)
            X_filtered = self._var_selector.fit_transform(X)
            if X_filtered.shape[1] == 0:
                raise ValueError(
                    f"All features removed during variance filtering. "
                    f"Try lowering var_threshold (current: {self.var_threshold})"
                )
            support = self._var_selector.get_support()
            n_removed = int((~support).sum())
            if n_removed > 0:
                logger.info(f"Removed {n_removed} low-variance features")
            self._feature_names = [
                c for c, keep in zip(self._cols_after_constant, support) if keep
            ]

        self._scaler = StandardScaler()
        self._scaler.fit(X_filtered)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._cols_after_nan is None:
            raise ValueError("Preprocessor must be fitted before calling transform.")

        df = _drop_duplicate_feature_columns(
            df, context="OmicPreprocessor.transform", warn=False
        )
        df = df.reindex(columns=self._cols_after_constant)
        missing = df.isna()

        X = df.to_numpy(dtype=np.float64, copy=True)
        means = self._impute_means.reindex(self._cols_after_constant).to_numpy(
            dtype=np.float64
        )
        bad = ~np.isfinite(means)
        if bad.any():
            means = means.copy()
            means[bad] = 0.0
        miss = np.isnan(X)
        if miss.any():
            rows, cols = np.where(miss)
            X[rows, cols] = means[cols]

        np.clip(X, -EXTREME_VALUE_CLIP, EXTREME_VALUE_CLIP, out=X)

        if self.sample_median_center:
            # Only center samples that originally had observations; leave
            # all-NaN (absent modality) rows for the final remask.
            present = ~missing.all(axis=1).to_numpy()
            self._median_center_rows_inplace(X, present)

        if self._var_selector is not None:
            X_filtered = self._var_selector.transform(X)
        else:
            name_to_idx = {c: i for i, c in enumerate(self._cols_after_constant)}
            feat_idx = [name_to_idx[c] for c in self._feature_names]
            X_filtered = X[:, feat_idx]

        scaled = self._scaler.transform(X_filtered)

        result = pd.DataFrame(
            scaled,
            columns=self._feature_names,
            index=df.index,
        )

        missing = missing.reindex(columns=self._feature_names, fill_value=True)
        return result.mask(missing)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)


class MutationPreprocessor:
    """Train-fold feature selection for binary somatic mutation matrices.

    Keeps genes with training-fold mutation rate >= ``min_mut_rate`` (default
    1%). When ``max_features_per_omic > 0`` and more genes remain, retains the
    top-K by mutation count (original column order among the selected set).
    Does not scale; output stays {0, 1}. Sporadic NaNs among observed samples
    are treated as wild-type (0). All-NaN rows (absent modality after outer
    alignment) remain all-NaN.
    """

    def __init__(
        self,
        min_mut_rate: float = 0.01,
        max_features_per_omic: int = 0,
    ):
        self.min_mut_rate = float(min_mut_rate)
        self.max_features_per_omic = int(max_features_per_omic or 0)
        self._feature_names = None

    def fit(self, df: pd.DataFrame) -> "MutationPreprocessor":
        initial_shape = df.shape
        present_mask = df.notna().any(axis=1)
        n_absent = int((~present_mask).sum())
        if n_absent > 0:
            logger.debug(
                "Ignoring %d samples with no observed mutation values when fitting",
                n_absent,
            )
        if not present_mask.any():
            raise ValueError(
                "No samples with observed mutation values for preprocessing "
                f"(shape={initial_shape})."
            )

        fit_df = df.loc[present_mask]
        fit_df = _drop_duplicate_feature_columns(
            fit_df, context="MutationPreprocessor.fit"
        )
        num_cols = fit_df.select_dtypes(include="number").columns.tolist()
        if len(num_cols) == 0:
            raise ValueError("No numeric mutation columns found for preprocessing.")

        # Sporadic NaNs among present samples count as wild-type (0).
        X = fit_df.loc[:, num_cols].to_numpy(dtype=np.float64, copy=True)
        X = np.nan_to_num(X, nan=0.0)
        n = X.shape[0]
        mut_count = (X != 0).sum(axis=0)
        mut_rate = mut_count / max(n, 1)
        rate_keep = mut_rate >= self.min_mut_rate
        rate_idx = np.flatnonzero(rate_keep)
        if rate_idx.size == 0:
            raise ValueError(
                "All mutation features removed by recurrence filter "
                f"(min_mut_rate={self.min_mut_rate})."
            )

        if (
            self.max_features_per_omic > 0
            and rate_idx.size > self.max_features_per_omic
        ):
            k = self.max_features_per_omic
            # Among rate-qualified genes, keep top-k by count; preserve original
            # column order among the selected set (matches continuous top-k).
            counts_qual = mut_count[rate_idx]
            top_local = np.argpartition(counts_qual, -k)[-k:]
            keep_mask = np.zeros(rate_idx.size, dtype=bool)
            keep_mask[top_local] = True
            ordered_local = np.flatnonzero(keep_mask)
            keep_idx = rate_idx[ordered_local]
            logger.info(
                "MutationPreprocessor kept top-%d/%d rate>=%.3f genes by "
                "train-fold mutation count (from %d numeric columns)",
                k,
                int(rate_idx.size),
                self.min_mut_rate,
                len(num_cols),
            )
        else:
            keep_idx = rate_idx
            n_removed = len(num_cols) - int(keep_idx.size)
            if n_removed > 0:
                logger.info(
                    "MutationPreprocessor kept %d/%d genes "
                    "(train-fold rate>=%.3f)",
                    int(keep_idx.size),
                    len(num_cols),
                    self.min_mut_rate,
                )

        self._feature_names = [num_cols[i] for i in keep_idx]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._feature_names is None:
            raise ValueError("Preprocessor must be fitted before calling transform.")

        df = _drop_duplicate_feature_columns(
            df, context="MutationPreprocessor.transform", warn=False
        )
        # Modality presence from the full raw matrix (before gene selection).
        present_mask = df.notna().any(axis=1)
        result = df.reindex(columns=self._feature_names).astype(float)
        if present_mask.any():
            result.loc[present_mask] = result.loc[present_mask].fillna(0.0)
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)


def preprocessor_for_omic(
    omic: str,
    *,
    nan_threshold: float = DEFAULT_NAN_THRESHOLD,
    max_features_per_omic: int = 0,
):
    """Build the fold-fit preprocessor appropriate for ``omic``.

    RPPA and miRNA use the default z-score path without sample centring.
    """
    if is_mutation_omic(omic):
        return MutationPreprocessor(max_features_per_omic=max_features_per_omic)
    if is_ptm_omic(omic):
        return OmicPreprocessor(
            nan_threshold=max(float(nan_threshold), PTM_MIN_NAN_THRESHOLD),
            var_threshold=var_threshold_for_omic(omic),
            max_features_per_omic=max_features_per_omic,
            sample_median_center=True,
        )
    return OmicPreprocessor(
        nan_threshold=nan_threshold,
        var_threshold=var_threshold_for_omic(omic),
        max_features_per_omic=max_features_per_omic,
        sample_median_center=False,
    )


def preprocess_omics_for_fold(
    aligned: Dict[str, Any],
    omics_keys,
    train_idx,
    nan_threshold: float = DEFAULT_NAN_THRESHOLD,
    return_preprocessors: bool = False,
    max_features_per_omic: int = 0,
):
    """Fit preprocessing on the training fold and transform all samples."""
    preprocessed = {}
    preprocessors = {}
    for omic in omics_keys:
        preprocessor = preprocessor_for_omic(
            omic,
            nan_threshold=nan_threshold,
            max_features_per_omic=max_features_per_omic,
        )
        train_df = aligned[omic].iloc[train_idx]
        preprocessor.fit(train_df)
        preprocessed[omic] = preprocessor.transform(aligned[omic])
        preprocessors[omic] = preprocessor
        logger.debug(
            "Preprocessed %s on train fold: %s -> %s features",
            omic,
            aligned[omic].shape[1],
            preprocessed[omic].shape[1],
        )
    if return_preprocessors:
        return preprocessed, preprocessors
    return preprocessed


# In-process LRU of fold preprocessing: fits that share the same frames and fit
# split (e.g. every operator of one fold) reuse one preprocessing fit.
_PREPROCESS_CACHE_MAX = 32
_PREPROCESS_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[Dict[str, Any], Dict[str, Any]]]" = (
    OrderedDict()
)


def _frame_content_stamp(frame: Any) -> Tuple[Any, ...]:
    """Cheap stamp so in-place NaN edits miss the id()-keyed preprocess cache."""
    values = np.asarray(getattr(frame, "values", frame), dtype=float)
    return (tuple(int(s) for s in values.shape), int(np.isnan(values).sum()))


def _preprocess_cache_key(
    aligned: Dict[str, Any],
    omics_keys,
    train_idx,
    nan_threshold: float,
    max_features_per_omic: int,
) -> Tuple[Any, ...]:
    idx = np.ascontiguousarray(train_idx)
    return (
        tuple(id(aligned[k]) for k in omics_keys),
        tuple(_frame_content_stamp(aligned[k]) for k in omics_keys),
        tuple(omics_keys),
        hashlib.sha1(idx.tobytes()).hexdigest(),
        float(nan_threshold),
        int(max_features_per_omic or 0),
    )


def _get_or_fit_fold_preprocessing(
    aligned: Dict[str, Any],
    omics_keys,
    train_idx,
    *,
    nan_threshold: float = DEFAULT_NAN_THRESHOLD,
    max_features_per_omic: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    key = _preprocess_cache_key(
        aligned,
        omics_keys,
        train_idx,
        nan_threshold,
        max_features_per_omic,
    )
    cached = _PREPROCESS_CACHE.get(key)
    if cached is not None:
        _PREPROCESS_CACHE.move_to_end(key)
        logger.info(
            "Reusing cached fold preprocessing for %d omics",
            len(omics_keys),
        )
        preprocessed, preprocessors = cached
        return dict(preprocessed), dict(preprocessors)

    preprocessed, preprocessors = preprocess_omics_for_fold(
        aligned,
        omics_keys,
        train_idx,
        nan_threshold=nan_threshold,
        return_preprocessors=True,
        max_features_per_omic=max_features_per_omic,
    )
    _PREPROCESS_CACHE[key] = (dict(preprocessed), dict(preprocessors))
    while len(_PREPROCESS_CACHE) > _PREPROCESS_CACHE_MAX:
        _PREPROCESS_CACHE.popitem(last=False)
    return preprocessed, preprocessors


def preprocess_data(
    df: pd.DataFrame,
    nan_threshold: float = 0.05,
    var_threshold: float = 0.2
) -> pd.DataFrame:
    """
    Preprocesses a given dataframe with several steps:

    - Removes columns with a high percentage of missing values.
    - Imputes missing values using the column mean.
    - Removes constant columns (i.e., columns with only one unique value).
    - Clips extreme values to a predefined range.
    - Removes low-variance features based on a specified threshold.
    - Applies z-score normalization to standardize the data.

    Parameters:
    ----------
    df : pd.DataFrame
        Input dataframe containing omics data.
    nan_threshold : float, optional
        Maximum allowed proportion of missing values in a column
        (default: 0.05).
    var_threshold : float, optional
        Minimum variance threshold for feature selection (default: 0.2).

    Returns:
    -------
    pd.DataFrame
        The processed dataframe with cleaned and normalized data.

    Raises:
    ------
    ValueError
        If the resulting dataframe has no remaining features after
        preprocessing.

    Notes:
    ------
    - The function replaces missing values with the column mean.
    - Columns with only one unique value are removed.
    - Extreme values are clipped to prevent numerical instabilities.
    - Low-variance features are removed based on `var_threshold`.
    - The function applies z-score normalization column-wise.
    """
    return OmicPreprocessor(
        nan_threshold=nan_threshold,
        var_threshold=var_threshold,
    ).fit_transform(df)


def collect_indices(obj):
    """
    Recursively collect all index sets in a nested dict of DataFrames/Series.
    Returns a list of Index objects.
    """
    indices = []

    if isinstance(obj, (pd.DataFrame, pd.Series)):
        indices.append(obj.index)

    elif isinstance(obj, dict):
        for v in obj.values():
            indices.extend(collect_indices(v))

    else:
        raise ValueError(f"Unsupported data type {type(obj)} in alignment.")

    return indices


def apply_alignment(obj, common_idx, how='outer'):
    """
    Recursively apply index alignment to a nested dict.
    """
    if isinstance(obj, pd.DataFrame) or isinstance(obj, pd.Series):
        if how == "outer":
            return obj.reindex(common_idx)  # Fills missing with NaN
        elif how == "inner":
            return obj.loc[common_idx]
        else:
            raise ValueError(f"Unsupported alignment strategy: {how}")

    elif isinstance(obj, dict):
        return {k: apply_alignment(v, common_idx, how=how) for k, v in obj.items()}

    else:
        raise ValueError(f"Unsupported type {type(obj)} during alignment.")


def align_datasets(datasets: Dict[str, Any], how: str = "outer") -> Dict[str, Any]:
    """
    Recursively align all datasets (including nested dictionaries)
    based on their sample indices.
    
    Parameters:
    -----------
    datasets : dict
        Nested dictionary of DataFrames/Series to align
    how : str, {'outer', 'inner'}
        Alignment strategy:
        - 'outer': retain all samples present in any dataset, fill missing with NaN
        - 'inner': retain only samples present in all datasets
    
    Returns:
    --------
    dict
        Aligned datasets with consistent sample indices.
    """
    if not datasets:
        raise ValueError("At least one dataset must be provided.")

    # Collect all indices
    all_indices = collect_indices(datasets)
    common_idx = all_indices[0]

    for idx in all_indices[1:]:
        prev = len(common_idx)
        if how == "outer":
            common_idx = common_idx.union(idx)
        elif how == "inner":
            common_idx = common_idx.intersection(idx)
        else:
            raise ValueError(f"Unsupported alignment strategy: {how}")
        logger.debug(f"Aligning ({how}): {prev} -> {len(common_idx)}")

    if how == "inner" and len(common_idx) == 0:
        raise ValueError("No common sample indices across datasets.")

    logger.info(f"Alignment complete ({how}). {len(common_idx)} samples retained.")

    # Apply alignment recursively
    return apply_alignment(datasets, common_idx, how=how)


def drop_all_nan_omics_samples(data: dict) -> dict:
    """
    Remove samples where all omics are NaN (targets are ignored).
    """
    omic_keys = [k for k in data if k != "targets"]
    if not omic_keys:
        raise ValueError("No omics found in data.")

    keep_rows = None
    for k in omic_keys:
        df = data[k]
        mask = df.notna().any(axis=1)
        keep_rows = mask if keep_rows is None else (keep_rows | mask)

    # Counts for logging
    n_before = next(v.shape[0] for v in data.values() if isinstance(v, pd.DataFrame))
    n_after = int(keep_rows.sum())

    cleaned = {}
    for k, v in data.items():
        if isinstance(v, pd.DataFrame):
            cleaned[k] = v.loc[keep_rows]
        elif isinstance(v, dict):
            cleaned[k] = {t: s.loc[keep_rows] for t, s in v.items()}
        else:
            raise ValueError(f"Unsupported type {type(v)} for key '{k}'")

    logger.info(
        f"Removed {n_before - n_after} samples with all-NaN omics "
        f"({n_after}/{n_before} samples retained).")

    return cleaned


def cohort_from_sample_id(sample_id: str) -> str:
    """Extract the project/cohort token from a prefixed sample id."""
    return str(sample_id).split("::", 1)[0]


def filter_samples_by_ids(
    data: dict,
    *,
    exclude_ids=None,
    include_ids=None,
) -> dict:
    """Filter a loaded multi-omics dict by sample ID membership.

    Exactly one of ``exclude_ids`` / ``include_ids`` should be provided.
    """
    if exclude_ids is None and include_ids is None:
        return data
    if exclude_ids is not None and include_ids is not None:
        raise ValueError("Pass only one of exclude_ids or include_ids.")

    omic_keys = [k for k in data if k not in ("targets", "target")]
    if not omic_keys:
        raise ValueError("No omics found in data.")
    index = data[omic_keys[0]].index

    if exclude_ids is not None:
        exclude_set = set(map(str, exclude_ids))
        keep = np.array([str(sid) not in exclude_set for sid in index], dtype=bool)
        mode = "exclude"
        n_requested = len(exclude_set)
    else:
        include_set = set(map(str, include_ids))
        keep = np.array([str(sid) in include_set for sid in index], dtype=bool)
        mode = "include"
        n_requested = len(include_set)

    n_before = len(index)
    n_after = int(keep.sum())
    n_matched = n_before - n_after if mode == "exclude" else n_after
    if n_after == 0:
        raise ValueError(f"Filtering with {mode} left 0 samples.")
    # IDs that match no loaded sample are an error, not a silent no-op.
    if n_matched == 0:
        raise ValueError(
            f"Sample filter ({mode} {n_requested} ids) matched 0 samples in "
            f"a pool of {n_before}. Hold-out IDs are likely from a different "
            f"project list / project_idx ordering."
        )
    if mode == "include" and n_matched < n_requested:
        missing = n_requested - n_matched
        raise ValueError(
            f"Sample filter (include {n_requested} ids) matched only "
            f"{n_matched}/{n_requested} ({missing} ids absent from pool)."
        )

    filtered: Dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, (pd.DataFrame, pd.Series)):
            filtered[k] = v.loc[keep]
        elif isinstance(v, dict):
            filtered[k] = {
                t: (s.loc[keep] if hasattr(s, "loc") else s)
                for t, s in v.items()
            }
        else:
            filtered[k] = v

    logger.info(
        "Sample filter (%s %d ids, matched %d): %d -> %d samples retained.",
        mode,
        n_requested,
        n_matched,
        n_before,
        n_after,
    )
    return filtered


def load_holdout_ids(path: str) -> List[str]:
    """Load a hold-out ID JSON (patient / sample ID list)."""
    import json

    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [str(x) for x in payload]
    if isinstance(payload, dict) and "holdout_ids" in payload:
        return [str(x) for x in payload["holdout_ids"]]
    raise ValueError(
        f"Unrecognized holdout JSON format in {path}; expected list or "
        "{'holdout_ids': [...]} envelope."
    )


def load_multi_project_data(projects, omics_layers, target_list, missing_values=False):
    omics_dict = {omic: [] for omic in omics_layers}
    target_dict = {t: [] for t in target_list}

    for project_idx, project in enumerate(projects):
        # Load omics
        for omic in omics_layers:
            df = get_omic(project, omic, preprocess=False)
            df = df.copy()
            df.index = prefix_sample_index(project, project_idx, df.index)
            omics_dict[omic].append(df)

        # Load targets
        clinical_df = get_omic(project, "clinical", False).copy()
        clinical_df.index = prefix_sample_index(project, project_idx, clinical_df.index)
        for t in target_list:
            if t == 'tumor_type':
                target_dict[t].append(pd.Series(
                    [project] * clinical_df.shape[0],
                    index=clinical_df.index, name=t))
            elif t in ('status_h', 'pathologic_stage_h') or discrete_time_horizon_days(t):
                target_dict[t].append(
                    resolve_tcga_harmonized_target(clinical_df, t).rename(t)
                )
            elif t == 'molecular_subtype_h':
                from chiomics.data.subtypes import resolve_molecular_subtype

                codes, _names, _counts = resolve_molecular_subtype(
                    project, sample_index=list(clinical_df.index)
                )
                target_dict[t].append(codes.rename(t))
            else:
                target_dict[t].append(clinical_df[t])

    # Concatenate across projects
    data_alignment = 'outer' if missing_values else 'inner'
    for omic in omics_dict:
        omics_dict[omic] = pd.concat(omics_dict[omic], axis=0, join=data_alignment, sort=False)

    for t in target_dict:
        target_dict[t] = pd.concat(target_dict[t], axis=0)

    # Combine into unified structure
    full_dict = {**omics_dict, "targets": target_dict}

    dataset = align_datasets(full_dict, data_alignment)

    return drop_all_nan_omics_samples(dataset)


class MultiOmicsDataset(Dataset):
    def __init__(
        self,
        omics_tensors,
        y_oh,
        y_int=None,
        sample_ids=None,
        feature_names=None,
        omics_keys=None,
        class_names=None,
    ):
        self.omics_tensors = omics_tensors
        self.y_int = y_int
        self.y_oh = y_oh

        # ---- Metadata (non-tensor) ----
        self.sample_ids = sample_ids
        self.feature_names = feature_names
        self.omics_keys = omics_keys
        self.class_names = class_names

    def __len__(self):
        return len(self.y_int)

    def __getitem__(self, idx):
        items = [t[idx] for t in self.omics_tensors]
        items.append(self.y_oh[idx])

        if self.y_int is not None:
            items.append(self.y_int[idx])

        return tuple(items)


def _make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int) -> None:
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_fn


#: Keys of an aligned-data dict that are not omics blocks.
NON_OMIC_ALIGNED_KEYS = ("target", "targets", "survival_time", "split_positions")


def _explicit_split_positions(aligned, labels, n_samples):
    """Validate ``aligned['split_positions']`` = {'train', 'val', 'test'} row positions."""
    positions = aligned.get("split_positions")
    if not isinstance(positions, dict):
        raise ValueError("split_mode='explicit' requires aligned['split_positions']")
    out = []
    for name in ("train", "val", "test"):
        if name not in positions:
            raise ValueError(f"split_positions is missing {name!r}")
        idx = np.asarray(positions[name], dtype=int).reshape(-1)
        if idx.size == 0:
            raise ValueError(f"split_positions[{name!r}] is empty")
        if idx.min() < 0 or idx.max() >= n_samples:
            raise ValueError(f"split_positions[{name!r}] out of range")
        if np.any(labels[idx] == -1):
            raise ValueError(f"split_positions[{name!r}] contains unlabelled rows")
        out.append(np.sort(idx))
    train, val, test = out
    if (
        np.intersect1d(train, val).size
        or np.intersect1d(train, test).size
        or np.intersect1d(val, test).size
    ):
        raise ValueError("split_positions train / val / test must be disjoint")
    return train, val, test


def make_dataloaders(
    aligned,
    batch_size=16,
    seed=42,
    model_seed=None,
    cv_splits: int = 1,
    cv_fold: int = 0,
    val_ratio: float = TRAIN_TEST_SPLIT,
    num_workers: int = 0,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    split_mode: str = "standard",
    loco_cohort: str = None,
    max_features_per_omic: int = 0,
    train_subsample_frac: float = 1.0,
):
    loader_seed = model_seed if model_seed is not None else seed

    # ---- Stable omics order ----
    omics_keys = [
        k
        for k in aligned.keys()
        if k not in NON_OMIC_ALIGNED_KEYS
    ]

    # ---- Targets (used for stratified splitting) ----
    # pandas categorical: -1 == missing (NaN)
    labels = aligned["target"].astype("category").cat.codes.to_numpy().copy()
    target_int = torch.from_numpy(labels).long()

    survival_mode = "survival_time" in aligned
    if survival_mode:
        times = pd.to_numeric(aligned["survival_time"], errors="coerce").to_numpy(
            dtype=np.float32
        )
        target_oh = torch.from_numpy(times).float().unsqueeze(1)
        # Usable survival samples need finite time AND known event label.
        usable = np.isfinite(times) & (labels != -1)
        labels = labels.copy()
        labels[~usable] = -1
        target_int = torch.from_numpy(labels).long()
        # Event classes (typically {0, 1}); needed by MultiOmicsDataset metadata.
        target_classes = np.unique(aligned["target"].dropna())
    else:
        # One-hot labels (zeros for missing)
        target_classes = np.unique(aligned["target"].dropna())
        target_onehot = (
            pd.get_dummies(aligned["target"])
            .reindex(
                columns=target_classes,
                fill_value=0,
            )
            .values
        )
        target_oh = torch.from_numpy(target_onehot).float()

    n_samples = len(target_int)

    # ---- Stratified split (labeled samples only) ----
    labeled_idx = np.where(labels != -1)[0]
    unlabeled_idx = np.where(labels == -1)[0]

    if len(labeled_idx) == 0:
        raise ValueError("No labeled samples available. At least one labeled sample is required.")

    def _safe_stratified_split(indices, test_size, random_state):
        y = labels[indices]
        unique, counts = np.unique(y, return_counts=True)
        can_stratify = len(unique) > 1 and np.all(counts >= 2)
        return train_test_split(
            indices,
            test_size=test_size,
            stratify=y if can_stratify else None,
            random_state=random_state,
        )

    sample_ids_all = aligned[omics_keys[0]].index.to_numpy()

    if float(train_subsample_frac) < 1.0 and (split_mode == "loco" or cv_splits <= 1):
        raise ValueError(
            "train_subsample_frac < 1 requires standard split mode with cv_splits > 1"
        )

    if split_mode == "explicit":
        # Caller-fixed fit / val / test positions (synthetic worlds); test rows
        # never reach preprocessing.
        train_labeled, val_idx, test_idx = _explicit_split_positions(
            aligned, labels, n_samples
        )
        trainval_labeled_idx = np.concatenate([train_labeled, val_idx])
        unlabeled_idx = np.array([], dtype=int)
    elif split_mode == "loco":
        if not loco_cohort:
            raise ValueError("split_mode='loco' requires loco_cohort")
        cohorts = np.array([cohort_from_sample_id(sid) for sid in sample_ids_all])
        test_mask = cohorts == str(loco_cohort)
        test_idx = np.where(test_mask & (labels != -1))[0]
        trainval_labeled_idx = np.where((~test_mask) & (labels != -1))[0]
        if len(test_idx) == 0 or len(trainval_labeled_idx) == 0:
            raise ValueError(
                f"LOCO split for cohort {loco_cohort!r} produced empty "
                f"train ({len(trainval_labeled_idx)}) or test ({len(test_idx)})."
            )
        train_labeled, val_idx = _safe_stratified_split(
            trainval_labeled_idx,
            test_size=val_ratio,
            random_state=seed,
        )
        # Unlabeled samples from non-test cohorts stay in train for reconstruction.
        unlabeled_idx = np.where((~test_mask) & (labels == -1))[0]
    elif cv_splits > 1:
        if cv_fold < 0 or cv_fold >= cv_splits:
            raise ValueError(f"cv_fold must be in [0, {cv_splits - 1}], got {cv_fold}")

        y_labeled = labels[labeled_idx]
        fold_splits = labeled_outer_folds(
            y_labeled.astype(int), n_folds=int(cv_splits), partition_seed=int(seed)
        )
        if cv_fold >= len(fold_splits):
            raise ValueError(
                f"cv_fold {cv_fold} out of range for {len(fold_splits)} usable folds"
            )
        trainval_pos, test_pos = fold_splits[cv_fold]
        # Sample-size ladder: shrink only the outer-train pool; test is fixed.
        trainval_pos = subsample_trainval_positions(
            trainval_pos,
            y_labeled.astype(int),
            frac=float(train_subsample_frac),
            partition_seed=int(seed),
            fold=int(cv_fold),
        )
        train_pos, val_pos = train_val_positions(
            trainval_pos,
            y_labeled.astype(int),
            val_ratio=float(val_ratio),
            partition_seed=int(seed),
            fold=int(cv_fold),
        )
        trainval_labeled_idx = labeled_idx[trainval_pos]
        test_idx = labeled_idx[test_pos]
        train_labeled = labeled_idx[train_pos]
        val_idx = labeled_idx[val_pos]
    else:
        trainval_labeled_idx, test_idx = _safe_stratified_split(
            labeled_idx,
            test_size=TRAIN_TEST_SPLIT,
            random_state=seed,
        )
        train_labeled, val_idx = _safe_stratified_split(
            trainval_labeled_idx,
            test_size=val_ratio,
            random_state=seed,
        )

    train_idx = np.concatenate([train_labeled, unlabeled_idx])

    # ---- Preprocess omics: fit on train, transform all splits ----
    # Cached across fusion operators that share the same aligned object + split.
    preprocessed_omics, fitted_preprocessors = _get_or_fit_fold_preprocessing(
        aligned,
        omics_keys,
        train_idx,
        max_features_per_omic=max_features_per_omic,
    )

    # ---- Metadata ----
    sample_ids = aligned[omics_keys[0]].index.to_numpy()
    feature_names = {
        k: preprocessed_omics[k].columns.to_numpy()
        for k in omics_keys
    }

    # ---- Omics tensors (numeric only) ----
    omics_tensors = [
        torch.from_numpy(
            preprocessed_omics[k].values.astype(np.float32, copy=False)
        )
        for k in omics_keys
    ]

    # ---- Sanity check ----
    for t in omics_tensors:
        assert t.shape[0] == n_samples, \
            "All omics must have same number of samples as target"

    # ---- Dataset (NaNs preserved; zero-fill happens in preprocess_modalities) ----
    dataset = MultiOmicsDataset(
        omics_tensors=omics_tensors,
        y_oh=target_oh,
        y_int=target_int,
        sample_ids=sample_ids,
        feature_names=feature_names,
        omics_keys=omics_keys,
        class_names=target_classes,
    )

    # ---- DataLoader settings ----
    nw = max(int(num_workers), 0)
    persistent = nw > 0
    worker_init_fn = _make_worker_init_fn(loader_seed) if nw > 0 else None
    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(loader_seed)

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)
    all_dataset = Subset(dataset, np.arange(n_samples))

    train_sampler = None
    val_sampler = None
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=loader_seed,
            drop_last=False,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            seed=loader_seed,
            drop_last=False,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=nw,
        persistent_workers=persistent,
        generator=shuffle_generator if train_sampler is None else None,
        worker_init_fn=worker_init_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=nw,
        persistent_workers=persistent,
        worker_init_fn=worker_init_fn,
    )
    # Eval-mode view of the training fold: has y_int so extract_embeddings can unpack correctly
    probe_train_dataset = Subset(dataset, train_idx)

    # Full (non-sharded) loaders for rank-0 metrics / post-training eval under DDP.
    full_val_loader = val_loader
    test_loader = None
    all_loader = None
    probe_train_loader = None
    if not distributed or rank == 0:
        if distributed:
            full_val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=nw,
                persistent_workers=persistent,
                worker_init_fn=worker_init_fn,
            )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=nw,
            persistent_workers=persistent,
            worker_init_fn=worker_init_fn,
        )
        all_loader = DataLoader(
            all_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=nw,
            persistent_workers=persistent,
            worker_init_fn=worker_init_fn,
        )
        probe_train_loader = DataLoader(
            probe_train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=nw,
            persistent_workers=persistent,
            worker_init_fn=worker_init_fn,
        )
    else:
        full_val_loader = None

    return (
        train_loader,
        val_loader,
        test_loader,
        all_loader,
        probe_train_loader,
        full_val_loader,
        fitted_preprocessors,
    )


def apply_fitted_preprocessors(
    aligned: Dict[str, Any],
    omics_keys: List[str],
    preprocessors: Dict[str, Union[OmicPreprocessor, MutationPreprocessor]],
) -> Dict[str, pd.DataFrame]:
    """Transform aligned raw omics with TCGA-fitted preprocessors (for transfer eval)."""
    return {
        omic: preprocessors[omic].transform(aligned[omic])
        for omic in omics_keys
        if omic in preprocessors
    }


def make_inference_dataloader(
    aligned: Dict[str, Any],
    batch_size: int = 16,
    num_workers: int = 0,
    class_names=None,
) -> DataLoader:
    """Single DataLoader over all samples (preprocessed omics + target already aligned).

    Parameters
    ----------
    class_names :
        Optional ordered class labels from training. When provided, one-hot /
        category codes are aligned to this order so a hold-out or transfer
        subset that is missing a class does not silently renumber labels.
    """
    omics_keys = [k for k in aligned.keys() if k not in ("targets", "target")]
    target_series = aligned["target"]

    if class_names is None:
        class_names = np.unique(target_series.dropna())
    else:
        class_names = np.asarray(class_names)
        observed = set(np.asarray(target_series.dropna()))
        expected = set(class_names.tolist())
        unexpected = observed - expected
        if unexpected:
            raise ValueError(
                f"Evaluation target contains classes {sorted(unexpected)} "
                f"not in training class_names={list(class_names)}."
            )

    # Map to training class order; unseen / NaN -> -1.
    code_map = {name: i for i, name in enumerate(class_names.tolist())}
    labels = np.array(
        [
            code_map.get(v, -1) if (v == v and v is not None) else -1
            for v in target_series.to_numpy()
        ],
        dtype=np.int64,
    )
    target_int = torch.from_numpy(labels).long()
    target_onehot = (
        pd.get_dummies(target_series)
        .reindex(columns=class_names, fill_value=0)
        .values
    )
    target_oh = torch.from_numpy(target_onehot).float()

    sample_ids = aligned[omics_keys[0]].index.to_numpy()
    feature_names = {k: aligned[k].columns.to_numpy() for k in omics_keys}
    omics_tensors = [
        torch.from_numpy(aligned[k].values.astype(np.float32, copy=False))
        for k in omics_keys
    ]

    dataset = MultiOmicsDataset(
        omics_tensors=omics_tensors,
        y_oh=target_oh,
        y_int=target_int,
        sample_ids=sample_ids,
        feature_names=feature_names,
        omics_keys=omics_keys,
        class_names=class_names,
    )

    nw = max(int(num_workers), 0)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        persistent_workers=nw > 0,
    )
