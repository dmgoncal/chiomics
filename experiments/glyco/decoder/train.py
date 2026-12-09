"""Training loop of the factorized decoder.

The framework's loop assumes one fixed-width reconstruction target per omic; here
each patient has a variable set of (site, glycan) targets with a two-headed loss,
so the loop is separate. It reuses the XVAE encoder, ``EarlyStopper`` and the
checkpoint helpers.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from chiomics.common.constants import CPTAC_DIR
from chiomics.data.cptac import load_cptac_context
from experiments.glyco.decoder.data import (
    GlycoLongTable,
    build_glyco_long_table,
    cache_glycan_features,
    cache_site_features,
    load_glyco_raw,
    merge_glyco_long_tables,
)
from chiomics.data.utils import OmicPreprocessor, var_threshold_for_omic
from experiments.glyco.decoder.baselines import evaluate_predictions
from experiments.glyco.decoder.losses import GlycoLossWeights, compute_glyco_losses
from experiments.glyco.decoder.model import CohortAdversary, GlycoXVAE
from chiomics.learning.train import compute_loss_multiplier
from chiomics.learning.utils import EarlyStopper

logger = logging.getLogger(__name__)


# ============================================================================
# Data bundle: everything the model needs, precomputed once on CPU/GPU
# ============================================================================

@dataclass
class GlycoTrainingBundle:
    table: GlycoLongTable
    context_modalities: List[str]
    # Raw (aligned, NaN-preserving) context matrices. ``prepare`` caches these;
    # ``finalize_context_for_fold`` fits OmicPreprocessor on train patients
    # only and fills the tensor fields below.
    context_raw: Dict[str, pd.DataFrame]
    # Raw protein matrix for the gene-abundance decoder side channel
    # (unfiltered by variance threshold; z-scored in finalize).
    protein_raw: Optional[pd.DataFrame]
    context_x: List[torch.Tensor]  # zero-filled, one tensor per modality [n_samples, dim]
    context_masks: List[torch.Tensor]  # 1.0 = observed feature
    modality_presence: torch.Tensor  # [n_samples, n_modalities]
    site_features: torch.Tensor  # [n_sites, PEPTIDE_FEATURE_DIM]
    glycan_features: torch.Tensor  # [n_glycans, GLYCAN_FEATURE_DIM]
    gene_abundance_by_site: torch.Tensor  # [n_samples, n_sites], z-scored, 0 where missing
    gene_missing_by_site: torch.Tensor  # [n_samples, n_sites], 1.0 where missing
    cohort_to_id: Dict[str, int]
    row_cohort_id: torch.Tensor  # [n_rows] long
    sample_cohort_id: torch.Tensor  # [n_samples] long
    context_finalized: bool = False
    # Fold-fit per-(site, glycan) mean prior [n_sites, n_glycans]; None/zeros until attached.
    site_glycan_mean_prior: Optional[torch.Tensor] = None

    @property
    def n_cohorts(self) -> int:
        return len(self.cohort_to_id)

    def to(self, device: torch.device) -> "GlycoTrainingBundle":
        self.context_x = [x.to(device) for x in self.context_x]
        self.context_masks = [m.to(device) for m in self.context_masks]
        self.modality_presence = self.modality_presence.to(device)
        self.site_features = self.site_features.to(device)
        self.glycan_features = self.glycan_features.to(device)
        self.gene_abundance_by_site = self.gene_abundance_by_site.to(device)
        self.gene_missing_by_site = self.gene_missing_by_site.to(device)
        if self.site_glycan_mean_prior is not None:
            self.site_glycan_mean_prior = self.site_glycan_mean_prior.to(device)
        self.row_cohort_id = self.row_cohort_id.to(device)
        self.sample_cohort_id = self.sample_cohort_id.to(device)
        return self


def _zscore_by_cohort_fold_fit(
    df: pd.DataFrame,
    cohort_labels: np.ndarray,
    train_idx: np.ndarray,
) -> pd.DataFrame:
    """Z-score ``df`` using train-only mean/std, estimated per cohort.

    Cohorts with no train samples (e.g. a Gate 2 transfer cohort) fall back
    to the global train mean/std -- the statistics a deployed model would
    carry from the training distribution.
    """
    train_idx = np.asarray(train_idx, dtype=int)
    if len(train_idx) == 0:
        raise ValueError("train_idx must be non-empty to fit z-score statistics.")
    is_train = np.zeros(len(df), dtype=bool)
    is_train[train_idx] = True
    global_mean = df.iloc[train_idx].mean(axis=0, skipna=True)
    global_std = df.iloc[train_idx].std(axis=0, skipna=True).replace(0.0, 1.0)

    out = df.copy()
    for cohort in np.unique(cohort_labels):
        rows = np.where(cohort_labels == cohort)[0]
        fit_rows = rows[is_train[rows]]
        if len(fit_rows) > 0:
            mean = df.iloc[fit_rows].mean(axis=0, skipna=True)
            std = df.iloc[fit_rows].std(axis=0, skipna=True).replace(0.0, 1.0)
        else:
            mean, std = global_mean, global_std
        out.iloc[rows] = (df.iloc[rows] - mean) / std
    return out


def _fill_gene_abundance_side_channel(
    protein_z: pd.DataFrame,
    site_table: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map z-scored protein abundance onto (sample, site) for the decoder."""
    gene_cols = protein_z.columns
    gene_pos = {g: i for i, g in enumerate(gene_cols)}
    site_gene = site_table["gene"].to_numpy()
    site_gene_col = np.array([gene_pos.get(g, -1) for g in site_gene])

    protein_values = protein_z.to_numpy(dtype=np.float32)
    n_samples = protein_values.shape[0]
    n_sites = len(site_gene_col)
    found = site_gene_col >= 0
    gene_abundance_by_site = np.zeros((n_samples, n_sites), dtype=np.float32)
    gene_missing_by_site = np.ones((n_samples, n_sites), dtype=np.float32)
    if found.any():
        cols = site_gene_col[found]
        sub = protein_values[:, cols]
        valid = ~np.isnan(sub)
        gene_abundance_by_site[:, found] = np.nan_to_num(sub, nan=0.0)
        gene_missing_by_site[:, found] = (~valid).astype(np.float32)
    return gene_abundance_by_site, gene_missing_by_site


def finalize_context_for_fold(
    bundle: "GlycoTrainingBundle",
    train_sample_idx: np.ndarray,
) -> "GlycoTrainingBundle":
    """Fit context preprocessing on train patients and transform all samples.

    Applies the same fold-clean convention as
    ``chiomics.data.utils.preprocess_omics_for_fold``: variance / missingness
    thresholds and standardization are estimated on ``train_sample_idx`` only,
    then applied to every sample (including val/test/transfer). Per-omic
    variance thresholds use ``var_threshold_for_omic`` so scnv/methylation are
    not wiped out by the RNA-seq-calibrated default of 0.2.
    """
    if not getattr(bundle, "context_raw", None):
        raise ValueError(
            "Bundle has no context_raw; run experiments.glyco.decoder.prepare."
        )
    train_idx = np.asarray(train_sample_idx, dtype=int)
    if len(train_idx) == 0:
        raise ValueError("train_sample_idx must be non-empty.")

    context_x: List[torch.Tensor] = []
    context_masks: List[torch.Tensor] = []
    kept_modalities: List[str] = []
    for modality in bundle.context_modalities:
        raw = bundle.context_raw.get(modality)
        if raw is None or raw.shape[1] == 0:
            logger.warning("Modality '%s' missing from context_raw; dropping.", modality)
            continue
        preprocessor = OmicPreprocessor(
            var_threshold=var_threshold_for_omic(modality),
        )
        try:
            preprocessor.fit(raw.iloc[train_idx])
            processed = preprocessor.transform(raw)
        except ValueError as exc:
            logger.warning(
                "Modality '%s' has no usable columns after fold-fit preprocessing (%s); dropping.",
                modality, exc,
            )
            continue
        values = processed.to_numpy(dtype=np.float32)
        mask = (~np.isnan(values)).astype(np.float32)
        context_x.append(torch.from_numpy(np.nan_to_num(values, nan=0.0)))
        context_masks.append(torch.from_numpy(mask))
        kept_modalities.append(modality)
        logger.info(
            "Fold-fit %s: %d -> %d features (var_threshold=%s)",
            modality, raw.shape[1], values.shape[1], var_threshold_for_omic(modality),
        )

    n_samples = len(bundle.table.sample_table)
    modality_presence = (
        torch.stack([(m > 0).any(dim=1).float() for m in context_masks], dim=1)
        if context_masks
        else torch.zeros(n_samples, 0)
    )

    n_sites = bundle.table.n_sites()
    if bundle.protein_raw is not None and bundle.protein_raw.shape[1] > 0:
        cohorts = bundle.table.sample_table["cohort"].to_numpy()
        protein_z = _zscore_by_cohort_fold_fit(bundle.protein_raw, cohorts, train_idx)
        gene_ab, gene_miss = _fill_gene_abundance_side_channel(
            protein_z, bundle.table.site_table
        )
    else:
        gene_ab = np.zeros((n_samples, n_sites), dtype=np.float32)
        gene_miss = np.ones((n_samples, n_sites), dtype=np.float32)

    bundle.context_modalities = kept_modalities
    bundle.context_x = context_x
    bundle.context_masks = context_masks
    bundle.modality_presence = modality_presence
    bundle.gene_abundance_by_site = torch.from_numpy(gene_ab)
    bundle.gene_missing_by_site = torch.from_numpy(gene_miss)
    bundle.context_finalized = True
    return bundle


def build_glyco_training_bundle(
    cohort_tissue_pairs: Sequence[Tuple[str, str]],
    context_modalities: Sequence[str],
    protein_modality: str = "protein",
    min_observed_for_centering: int = 2,
    data_dir: str = CPTAC_DIR,
) -> GlycoTrainingBundle:
    """Load, parse, and align everything needed to train ``GlycoXVAE``.

    ``cohort_tissue_pairs``: e.g. ``[("pdac", "tumor"), ("ov", "tumor")]``.
    Context omics are loaded block-by-block in the same order the glyco
    long tables are built, then reindexed onto each block's own glyco
    sample order -- this guarantees row-position alignment between
    ``table.sample_table`` and every context tensor without a fragile
    string-based join across cohorts (see inline comments).

    Context matrices are stored *raw* (NaN-preserving). Call
    ``finalize_context_for_fold`` after the patient split so variance
    filtering and standardization are fit on train patients only.
    """
    tables: List[GlycoLongTable] = []
    context_blocks: Dict[str, List[pd.DataFrame]] = {m: [] for m in context_modalities}
    cohort_per_sample_block: List[np.ndarray] = []

    for cohort, tissue in cohort_tissue_pairs:
        abundance, meta = load_glyco_raw(cohort, tissue, data_dir)
        table = build_glyco_long_table(
            abundance, meta, cohort=cohort, tissue=tissue,
            min_observed_for_centering=min_observed_for_centering,
        )
        tables.append(table)

        sample_order = table.sample_table["sample_id"].to_numpy()
        cohort_per_sample_block.append(np.full(len(sample_order), cohort))

        ctx = load_cptac_context(
            cohort, context_modalities, tissue=tissue, missing_values=True, data_dir=data_dir
        )
        for modality in context_modalities:
            block = ctx.get(modality)
            if block is None:
                block = pd.DataFrame(index=sample_order)
            else:
                block = block.reindex(sample_order)
            context_blocks[modality].append(block)

    merged_table = merge_glyco_long_tables(tables)
    cohorts_sorted = sorted({c for c, _ in cohort_tissue_pairs})
    cohort_to_id = {c: i for i, c in enumerate(cohorts_sorted)}

    sample_cohorts = np.concatenate(cohort_per_sample_block)
    sample_cohort_id = torch.tensor(
        [cohort_to_id[c] for c in sample_cohorts], dtype=torch.long
    )
    row_cohort_id = sample_cohort_id[torch.as_tensor(merged_table.sample_idx, dtype=torch.long)]

    sample_ids = merged_table.sample_table["sample_id"].to_numpy()
    context_raw: Dict[str, pd.DataFrame] = {}
    kept_modalities: List[str] = []
    for modality in context_modalities:
        combined = pd.concat(context_blocks[modality], axis=0, sort=False)
        combined = combined.reindex(sample_ids)
        if combined.shape[1] == 0 or not bool(combined.notna().any().any()):
            logger.warning("Modality '%s' has no observed values; dropping.", modality)
            continue
        context_raw[modality] = combined
        kept_modalities.append(modality)

    protein_raw: Optional[pd.DataFrame] = None
    if protein_modality in context_blocks and context_blocks[protein_modality]:
        protein_combined = pd.concat(context_blocks[protein_modality], axis=0, sort=False)
        protein_raw = protein_combined.reindex(sample_ids)
        if protein_raw.shape[1] == 0 or not bool(protein_raw.notna().any().any()):
            protein_raw = None

    n_samples = len(merged_table.sample_table)
    n_sites = merged_table.n_sites()
    site_features = torch.from_numpy(cache_site_features(merged_table.site_table))
    glycan_features = torch.from_numpy(cache_glycan_features(merged_table.glycan_table))

    return GlycoTrainingBundle(
        table=merged_table,
        context_modalities=kept_modalities,
        context_raw=context_raw,
        protein_raw=protein_raw,
        context_x=[],
        context_masks=[],
        modality_presence=torch.zeros(n_samples, 0),
        site_features=site_features,
        glycan_features=glycan_features,
        gene_abundance_by_site=torch.zeros(n_samples, n_sites),
        gene_missing_by_site=torch.ones(n_samples, n_sites),
        cohort_to_id=cohort_to_id,
        row_cohort_id=row_cohort_id,
        sample_cohort_id=sample_cohort_id,
        context_finalized=False,
    )


# ============================================================================
# Patient-level train/validation/test split (held-out patients, not held-out
# cells of seen patients)
# ============================================================================

def split_samples(
    bundle: GlycoTrainingBundle,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sample indices (patients) into train/val/test, stratified by cohort."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    cohorts = bundle.table.sample_table["cohort"].to_numpy()
    for cohort in np.unique(cohorts):
        idx = np.where(cohorts == cohort)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        n_val = max(1, int(round(len(idx) * val_size)))
        test_idx.append(idx[:n_test])
        val_idx.append(idx[n_test:n_test + n_val])
        train_idx.append(idx[n_test + n_val:])
    return (
        np.sort(np.concatenate(train_idx)) if train_idx else np.array([], dtype=int),
        np.sort(np.concatenate(val_idx)) if val_idx else np.array([], dtype=int),
        np.sort(np.concatenate(test_idx)) if test_idx else np.array([], dtype=int),
    )


def rows_for_samples(table: GlycoLongTable, sample_idx: np.ndarray) -> np.ndarray:
    keep = np.zeros(table.n_samples(), dtype=bool)
    keep[sample_idx] = True
    return keep[table.sample_idx]


# ============================================================================
# Training loop
# ============================================================================

@dataclass
class GlycoTrainConfig:
    z_dim: int = 128
    site_embed_dim: int = 64
    glycan_embed_dim: int = 32
    bilinear_rank: int = 32
    decoder_hidden_dim: int = 128
    # Deterministic AE by default: Stage-1 free-bits + VAE sampling crushed
    # detection/value on n≈98 PDAC patients. Re-enable with context_variational
    # and a much smaller kl_free_bits / divergence_target_weight if desired.
    context_variational: bool = False
    # Context-encoder defaults from the tuned XVAE recipe.
    context_reduction: float = 0.419409
    context_dropout: float = 0.081662
    context_layer_dropout: float = 0.081165
    latent_dropout: float = 0.188218
    fusion_type: str = "custom_transformer_bottleneck"
    decoder_dropout: float = 0.2
    reconstruct_context: bool = True
    context_constant_bottleneck: int = 512

    epochs: int = 300
    batch_size: int = 8192
    # Optimiser and KL defaults from the tuned XVAE recipe.
    learning_rate: float = 4.3e-5
    weight_decay: float = 2.0e-6
    early_stop_patience: int = 25
    grad_clip_norm: float = 1.0

    detection_weight: float = 1.0
    value_weight: float = 1.0
    # Convenience: when True, value_weight is forced to 0 at train time
    # (value head remains in the graph but contributes no gradient).
    detection_only: bool = False
    context_recon_weight: float = 0.5
    domain_adversary_weight: float = 0.0
    value_loss_type: str = "mse"

    kl_free_bits: float = 0.904077
    divergence_target_weight: float = 0.030075
    divergence_warmup_start: int = 0
    divergence_warmup_epochs: int = 20
    divergence_schedule_type: str = "sigmoid"

    # "total": early-stop / checkpoint on combined val loss (default).
    # "value_r2": checkpoint on highest val value R² (isolates value-head stall).
    # "detection_auc" / "detection_ap": preferred for detection-only runs.
    checkpoint_metric: str = "total"
    # When True, decoder receives the train-fold per-(site, glycan) mean prior
    # (fold-safe; 0 for unseen pairs). Separates "relearn the lookup" from
    # "add patient signal".
    use_site_glycan_mean_prior: bool = False
    # Feature-only ablations: zero patient-specific inputs while keeping the
    # same architecture and capacity.
    ablate_context: bool = False
    ablate_gene_abundance: bool = False

    seed: int = 42


def summarize_training_history(history: Dict[str, list]) -> Dict[str, object]:
    """Epoch of best total-loss vs best value R² (and the metrics at those epochs).

    Used to diagnose whether combined-loss checkpointing locked in a
    detection-dominated epoch before the value head finished improving.
    """
    val = history.get("val") or []
    if not val:
        return {}

    def _total(epoch_metrics: dict) -> float:
        return float(epoch_metrics.get("total", float("inf")))

    def _r2(epoch_metrics: dict) -> float:
        r2 = epoch_metrics.get("value_r2", float("-inf"))
        return float(r2) if r2 is not None and r2 == r2 else float("-inf")

    best_total_epoch = min(range(len(val)), key=lambda i: _total(val[i]))
    best_r2_epoch = max(range(len(val)), key=lambda i: _r2(val[i]))
    return {
        "n_epochs": len(val),
        "best_total_epoch": best_total_epoch,
        "best_total": _total(val[best_total_epoch]),
        "value_r2_at_best_total": val[best_total_epoch].get("value_r2"),
        "detection_auc_at_best_total": val[best_total_epoch].get("detection_auc"),
        "best_value_r2_epoch": best_r2_epoch,
        "best_value_r2": _r2(val[best_r2_epoch]),
        "total_at_best_value_r2": _total(val[best_r2_epoch]),
        "detection_auc_at_best_value_r2": val[best_r2_epoch].get("detection_auc"),
    }


def fit_site_glycan_mean_prior(
    table: GlycoLongTable,
    train_sample_idx: np.ndarray,
) -> np.ndarray:
    """Fold-safe per-(site, glycan) mean of centered values on train patients.

    Shape ``[n_sites, n_glycans]``. Unseen (site, glycan) pairs (and pairs
    with no usable train cells) are 0.0 — matching
    ``per_site_glycan_mean_baseline``'s fallback. Must be fit on train
    patients only so val/test never leak into the prior.
    """
    n_sites, n_glycans = table.n_sites(), table.n_glycans()
    sums = np.zeros((n_sites, n_glycans), dtype=np.float64)
    counts = np.zeros((n_sites, n_glycans), dtype=np.float64)
    train_keep = np.zeros(table.n_samples(), dtype=bool)
    train_keep[np.asarray(train_sample_idx, dtype=int)] = True
    usable = table.usable_mask() & train_keep[table.sample_idx]
    if usable.any():
        si = table.site_idx[usable].astype(np.int64)
        gi = table.glycan_idx[usable].astype(np.int64)
        vals = table.value[usable].astype(np.float64)
        np.add.at(sums, (si, gi), vals)
        np.add.at(counts, (si, gi), 1.0)
    means = np.zeros((n_sites, n_glycans), dtype=np.float32)
    nonempty = counts > 0
    means[nonempty] = (sums[nonempty] / counts[nonempty]).astype(np.float32)
    return means


def _checkpoint_score(cfg: GlycoTrainConfig, val_loss: float, val_metrics: Dict[str, float]) -> float:
    """Higher is better. Used for both best-checkpoint selection and early stopping."""
    if cfg.checkpoint_metric in ("value_r2", "detection_auc", "detection_ap"):
        score = val_metrics.get(cfg.checkpoint_metric, float("nan"))
        if score is None or score != score:  # NaN
            return float("-inf")
        return float(score)
    return -float(val_loss)


def _effective_divergence_weight(cfg: GlycoTrainConfig, epoch: int) -> float:
    """Warmup-scheduled KL weight for the current epoch (0 before warmup)."""
    if not cfg.context_variational or cfg.divergence_target_weight <= 0:
        return 0.0
    mult = compute_loss_multiplier(
        epoch,
        cfg.divergence_warmup_start,
        cfg.divergence_warmup_start + cfg.divergence_warmup_epochs,
        schedule_type=cfg.divergence_schedule_type,
        direction="up",
    )
    return mult * cfg.divergence_target_weight


def _apply_input_ablations(
    context_x_batch: List[torch.Tensor],
    modality_presence_batch: torch.Tensor,
    gene_abundance_batch: torch.Tensor,
    gene_missing_batch: torch.Tensor,
    ablate_context: bool = False,
    ablate_gene_abundance: bool = False,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero patient-specific inputs for feature-only ablations (Outcome B).

    Context ablation zeroes omics tensors and modality presence so the XVAE
    encoder sees a fully-missing patient (framework-native missing-modality
    path). Gene-abundance ablation zeroes the decoder side channel and marks
    it missing.
    """
    if ablate_context:
        context_x_batch = [torch.zeros_like(x) for x in context_x_batch]
        modality_presence_batch = torch.zeros_like(modality_presence_batch)
    if ablate_gene_abundance:
        gene_abundance_batch = torch.zeros_like(gene_abundance_batch)
        gene_missing_batch = torch.ones_like(gene_missing_batch)
    return context_x_batch, modality_presence_batch, gene_abundance_batch, gene_missing_batch


def _batches(n_rows: int, batch_size: int, generator: torch.Generator):
    perm = torch.randperm(n_rows, generator=generator)
    for start in range(0, n_rows, batch_size):
        yield perm[start:start + batch_size]


def _run_glyco_epoch(
    model: GlycoXVAE,
    bundle: GlycoTrainingBundle,
    row_indices: torch.Tensor,
    device: torch.device,
    cfg: GlycoTrainConfig,
    optimizer: Optional[torch.optim.Optimizer],
    adversary: Optional[CohortAdversary],
    train: bool,
    generator: torch.Generator,
    epoch: int = 0,
) -> Dict[str, float]:
    model.train(train)
    table = bundle.table
    sample_idx_all = torch.as_tensor(table.sample_idx, dtype=torch.long)
    site_idx_all = torch.as_tensor(table.site_idx, dtype=torch.long)
    glycan_idx_all = torch.as_tensor(table.glycan_idx, dtype=torch.long)
    detected_all = torch.as_tensor(table.detected, dtype=torch.bool)
    value_all = torch.as_tensor(np.nan_to_num(table.value, nan=0.0), dtype=torch.float32)
    usable_all = torch.as_tensor(table.usable_mask(), dtype=torch.bool)

    n_rows = row_indices.numel()
    totals: Dict[str, float] = {}
    n_batches = 0

    pos_weight = None
    frac_detected = float(detected_all[row_indices].float().mean().item()) if n_rows else 0.5
    if 0.0 < frac_detected < 1.0:
        pos_weight = (1.0 - frac_detected) / frac_detected
    divergence_weight = _effective_divergence_weight(cfg, epoch)
    weights = GlycoLossWeights(
        detection_weight=cfg.detection_weight,
        value_weight=cfg.value_weight,
        context_recon_weight=cfg.context_recon_weight,
        domain_adversary_weight=cfg.domain_adversary_weight,
        detection_pos_weight=pos_weight,
        divergence_weight=divergence_weight,
        kl_free_bits=cfg.kl_free_bits,
    )

    for batch_positions in _batches(n_rows, cfg.batch_size, generator):
        batch_rows = row_indices[batch_positions]

        sample_idx_batch = sample_idx_all[batch_rows]
        site_idx_batch = site_idx_all[batch_rows].to(device)
        glycan_idx_batch = glycan_idx_all[batch_rows].to(device)
        detected_batch = detected_all[batch_rows].to(device)
        value_batch = value_all[batch_rows].to(device)
        usable_batch = usable_all[batch_rows].to(device)
        cohort_batch = bundle.row_cohort_id[batch_rows.to(bundle.row_cohort_id.device)].to(device)

        unique_samples, inverse = torch.unique(sample_idx_batch, return_inverse=True)
        unique_samples = unique_samples.to(device)
        sample_of_row = inverse.to(device)

        context_x_batch = [x.index_select(0, unique_samples) for x in bundle.context_x]
        context_masks_batch = [m.index_select(0, unique_samples) for m in bundle.context_masks]
        modality_presence_batch = bundle.modality_presence.index_select(0, unique_samples)

        site_features_batch = bundle.site_features.index_select(0, site_idx_batch)
        glycan_features_batch = bundle.glycan_features.index_select(0, glycan_idx_batch)
        gene_abundance_batch = bundle.gene_abundance_by_site[
            sample_idx_batch.to(device), site_idx_batch
        ]
        gene_missing_batch = bundle.gene_missing_by_site[
            sample_idx_batch.to(device), site_idx_batch
        ]
        (
            context_x_batch, modality_presence_batch,
            gene_abundance_batch, gene_missing_batch,
        ) = _apply_input_ablations(
            context_x_batch, modality_presence_batch,
            gene_abundance_batch, gene_missing_batch,
            ablate_context=cfg.ablate_context,
            ablate_gene_abundance=cfg.ablate_gene_abundance,
        )
        cohort_onehot_batch = F.one_hot(cohort_batch, bundle.n_cohorts).float()
        site_glycan_mean_batch = None
        if cfg.use_site_glycan_mean_prior and bundle.site_glycan_mean_prior is not None:
            site_glycan_mean_batch = bundle.site_glycan_mean_prior[
                site_idx_batch, glycan_idx_batch
            ]

        with torch.set_grad_enabled(train):
            out = model(
                context_x_batch, site_features_batch, glycan_features_batch,
                gene_abundance_batch, gene_missing_batch, cohort_onehot_batch,
                sample_of_row, modality_presence=modality_presence_batch,
                site_glycan_mean=site_glycan_mean_batch,
            )

            cohort_logits, cohort_labels_batch = None, None
            if adversary is not None and weights.domain_adversary_weight > 0:
                cohort_logits = adversary(out["z_s_per_sample"])
                cohort_labels_batch = bundle.sample_cohort_id.to(device).index_select(0, unique_samples)

            losses = compute_glyco_losses(
                out["detection_logit"], out["value_pred"], detected_batch, value_batch, usable_batch,
                weights,
                context_recon=out["context_recon"], context_x=context_x_batch, context_masks=context_masks_batch,
                cohort_logits=cohort_logits, cohort_labels=cohort_labels_batch,
                value_loss_type=cfg.value_loss_type,
                means=out.get("means"),
                logvars=out.get("logvars"),
                modality_presence=modality_presence_batch,
            )

        if train:
            optimizer.zero_grad()
            losses["total"].backward()
            if cfg.grad_clip_norm > 0:
                params = list(model.parameters())
                if adversary is not None:
                    params += list(adversary.parameters())
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            optimizer.step()

        n_batches += 1
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v.detach().item())

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate_glyco_model(
    model: GlycoXVAE,
    bundle: GlycoTrainingBundle,
    row_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
    ablate_context: bool = False,
    ablate_gene_abundance: bool = False,
    context_sample_map: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Full-precision evaluation pass returning detection AUC/AP + value regression metrics.

    ``context_sample_map`` (length ``n_samples``, identity by default) remaps
    which patient's multi-omics context / gene abundance is fed for each
    row's real ``sample_idx``. Labels (site, glycan, detected) stay tied to
    the real sample — used by the context-shuffle null (Outcome A).
    """
    model.eval()
    table = bundle.table
    sample_idx_all = torch.as_tensor(table.sample_idx, dtype=torch.long)
    site_idx_all = torch.as_tensor(table.site_idx, dtype=torch.long)
    glycan_idx_all = torch.as_tensor(table.glycan_idx, dtype=torch.long)

    if context_sample_map is None:
        context_map_t = None
    else:
        context_map_t = torch.as_tensor(np.asarray(context_sample_map), dtype=torch.long)

    all_detection_logits, all_value_preds = [], []
    row_indices_t = torch.as_tensor(row_indices, dtype=torch.long)
    for start in range(0, len(row_indices_t), batch_size):
        batch_rows = row_indices_t[start:start + batch_size]
        sample_idx_batch = sample_idx_all[batch_rows]
        context_sample_idx_batch = (
            context_map_t[sample_idx_batch] if context_map_t is not None else sample_idx_batch
        )
        site_idx_batch = site_idx_all[batch_rows].to(device)
        glycan_idx_batch = glycan_idx_all[batch_rows].to(device)
        cohort_batch = bundle.row_cohort_id[batch_rows.to(bundle.row_cohort_id.device)].to(device)

        unique_samples, inverse = torch.unique(context_sample_idx_batch, return_inverse=True)
        unique_samples = unique_samples.to(device)
        sample_of_row = inverse.to(device)

        context_x_batch = [x.index_select(0, unique_samples) for x in bundle.context_x]
        modality_presence_batch = bundle.modality_presence.index_select(0, unique_samples)
        site_features_batch = bundle.site_features.index_select(0, site_idx_batch)
        glycan_features_batch = bundle.glycan_features.index_select(0, glycan_idx_batch)
        gene_abundance_batch = bundle.gene_abundance_by_site[
            context_sample_idx_batch.to(device), site_idx_batch
        ]
        gene_missing_batch = bundle.gene_missing_by_site[
            context_sample_idx_batch.to(device), site_idx_batch
        ]
        (
            context_x_batch, modality_presence_batch,
            gene_abundance_batch, gene_missing_batch,
        ) = _apply_input_ablations(
            context_x_batch, modality_presence_batch,
            gene_abundance_batch, gene_missing_batch,
            ablate_context=ablate_context,
            ablate_gene_abundance=ablate_gene_abundance,
        )
        cohort_onehot_batch = F.one_hot(cohort_batch, bundle.n_cohorts).float()
        site_glycan_mean_batch = None
        if (
            getattr(model, "use_site_glycan_mean_prior", False)
            and bundle.site_glycan_mean_prior is not None
        ):
            site_glycan_mean_batch = bundle.site_glycan_mean_prior[
                site_idx_batch, glycan_idx_batch
            ]

        out = model(
            context_x_batch, site_features_batch, glycan_features_batch,
            gene_abundance_batch, gene_missing_batch, cohort_onehot_batch,
            sample_of_row, modality_presence=modality_presence_batch,
            site_glycan_mean=site_glycan_mean_batch,
        )
        all_detection_logits.append(out["detection_logit"].cpu())
        all_value_preds.append(out["value_pred"].cpu())

    detection_logits = torch.cat(all_detection_logits).numpy()
    value_preds = torch.cat(all_value_preds).numpy()

    detected = table.detected[row_indices]
    value_target = table.value[row_indices]
    usable = table.usable_mask()[row_indices]

    metrics: Dict[str, float] = {}
    detection_probs = 1.0 / (1.0 + np.exp(-detection_logits))
    if 0 < detected.sum() < len(detected):
        metrics["detection_auc"] = float(roc_auc_score(detected, detection_probs))
        metrics["detection_ap"] = float(average_precision_score(detected, detection_probs))
    reg_metrics = evaluate_predictions(value_preds[usable], value_target[usable])
    metrics.update({f"value_{k}": v for k, v in reg_metrics.as_dict().items()})
    return metrics


def train_glyco_model(
    bundle: GlycoTrainingBundle,
    cfg: GlycoTrainConfig,
    device: torch.device,
    train_sample_idx: np.ndarray,
    val_sample_idx: np.ndarray,
) -> Tuple[GlycoXVAE, Dict[str, list]]:
    if not bundle.context_finalized:
        raise ValueError(
            "Bundle context is not finalized. Call finalize_context_for_fold("
            "bundle, train_sample_idx) after the patient split and before training."
        )
    if cfg.detection_only:
        cfg.value_weight = 0.0
        logger.info("detection_only=True: forcing value_weight=0.0")
    torch.manual_seed(cfg.seed)

    if cfg.use_site_glycan_mean_prior:
        prior = fit_site_glycan_mean_prior(bundle.table, train_sample_idx)
        bundle.site_glycan_mean_prior = torch.from_numpy(prior)
        logger.info(
            "Attached fold-safe site×glycan mean prior: %d/%d nonempty cells",
            int((prior != 0).sum()), prior.size,
        )
    else:
        bundle.site_glycan_mean_prior = None

    bundle = bundle.to(device)

    context_dims = [x.shape[1] for x in bundle.context_x]
    model = GlycoXVAE(
        context_input_dims=context_dims,
        z_dim=cfg.z_dim,
        site_feature_dim=bundle.site_features.shape[1],
        glycan_feature_dim=bundle.glycan_features.shape[1],
        n_cohorts=bundle.n_cohorts,
        site_embed_dim=cfg.site_embed_dim,
        glycan_embed_dim=cfg.glycan_embed_dim,
        bilinear_rank=cfg.bilinear_rank,
        decoder_hidden_dim=cfg.decoder_hidden_dim,
        context_variational=cfg.context_variational,
        context_reduction=cfg.context_reduction,
        context_dropout=cfg.context_dropout,
        context_layer_dropout=cfg.context_layer_dropout,
        latent_dropout=cfg.latent_dropout,
        fusion_type=cfg.fusion_type,
        decoder_dropout=cfg.decoder_dropout,
        reconstruct_context=cfg.reconstruct_context,
        context_constant_bottleneck=cfg.context_constant_bottleneck,
        use_site_glycan_mean_prior=cfg.use_site_glycan_mean_prior,
    ).to(device)
    logger.info(
        "GlycoXVAE context: variational=%s fusion=%s z_dim=%d "
        "checkpoint_metric=%s site_glycan_mean_prior=%s "
        "detection_only=%s ablate_context=%s ablate_gene_abundance=%s",
        cfg.context_variational, cfg.fusion_type, cfg.z_dim,
        cfg.checkpoint_metric, cfg.use_site_glycan_mean_prior,
        cfg.detection_only, cfg.ablate_context, cfg.ablate_gene_abundance,
    )

    adversary = None
    params = list(model.parameters())
    if cfg.domain_adversary_weight > 0:
        adversary = CohortAdversary(z_dim=cfg.z_dim, n_cohorts=bundle.n_cohorts).to(device)
        params += list(adversary.parameters())

    optimizer = torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    # ReduceLROnPlateau always minimizes; feed -score when maximizing value_r2.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    early_stopper = EarlyStopper(patience=cfg.early_stop_patience)

    train_row_mask = rows_for_samples(bundle.table, train_sample_idx)
    val_row_mask = rows_for_samples(bundle.table, val_sample_idx)
    train_rows = torch.as_tensor(np.where(train_row_mask)[0], dtype=torch.long)
    val_rows = np.where(val_row_mask)[0]

    if cfg.context_variational and cfg.divergence_target_weight > 0:
        logger.info(
            "KL regularization: free_bits=%.4f target_weight=%.6f warmup=%d..%d schedule=%s",
            cfg.kl_free_bits,
            cfg.divergence_target_weight,
            cfg.divergence_warmup_start,
            cfg.divergence_warmup_start + cfg.divergence_warmup_epochs,
            cfg.divergence_schedule_type,
        )

    generator = torch.Generator().manual_seed(cfg.seed)
    history: Dict[str, list] = {"train": [], "val": []}
    best_state, best_score = None, float("-inf")

    for epoch in range(cfg.epochs):
        t0 = time.time()
        train_metrics = _run_glyco_epoch(
            model, bundle, train_rows, device, cfg, optimizer, adversary,
            train=True, generator=generator, epoch=epoch,
        )
        val_metrics = evaluate_glyco_model(
            model, bundle, val_rows, device,
            ablate_context=cfg.ablate_context,
            ablate_gene_abundance=cfg.ablate_gene_abundance,
        )

        with torch.no_grad():
            val_loss_metrics = _run_glyco_epoch(
                model, bundle, torch.as_tensor(val_rows, dtype=torch.long), device, cfg,
                None, adversary, train=False, generator=generator, epoch=epoch,
            )
        val_loss = val_loss_metrics["total"]
        score = _checkpoint_score(cfg, val_loss, val_metrics)

        history["train"].append(train_metrics)
        history["val"].append({**val_metrics, "total": val_loss})

        # Always step LR on val_loss (stable scalar); checkpoint separately.
        scheduler.step(val_loss)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        logger.info(
            "epoch=%d train_total=%.4f val_total=%.4f val_det_auc=%.4f "
            "val_value_r2=%.4f ckpt_score=%.4f kl_w=%.5f (%.1fs)",
            epoch, train_metrics["total"], val_loss,
            val_metrics.get("detection_auc", float("nan")),
            val_metrics.get("value_r2", float("nan")),
            score,
            _effective_divergence_weight(cfg, epoch),
            time.time() - t0,
        )

        # EarlyStopper is lower-is-better: pass -score.
        if early_stopper(-score):
            logger.info("Early stopping at epoch %d", epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


# ============================================================================
# Checkpointing
# ============================================================================
# A thin, path-controllable analogue of chiomics.learning.utils.save_model /
# load_model (which derive their filename from every config key -- unwieldy
# for GlycoXVAE's larger config -- and always write under the fixed
# MODELS_DIR). Same {'model_state_dict', 'model_config'} checkpoint shape for
# consistency with the rest of the framework.

def save_glyco_checkpoint(model: GlycoXVAE, config: dict, path: str) -> None:
    import os as _os
    _os.makedirs(_os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "model_config": config}, path)


def load_glyco_checkpoint(path: str, map_location: str = "cpu") -> Tuple[GlycoXVAE, dict]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    config = checkpoint["model_config"]
    model = GlycoXVAE(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, config
