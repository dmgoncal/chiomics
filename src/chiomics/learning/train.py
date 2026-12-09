"""Loss computation, schedules and the training loop."""

import logging
import math
from collections import defaultdict
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import autocast
from torch.amp import GradScaler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from chiomics.common.constants import LOSS_FUNCTIONS
from chiomics.common.distributed import all_reduce_sum, is_distributed_active
from chiomics.data.utils import is_mutation_omic
from chiomics.learning.layers import preprocess_modalities
from chiomics.learning.losses import (
    CoxPHLoss,
    elementwise_recon_loss,
    mutation_recon_loss_spec,
)
from chiomics.learning.utils import EarlyStopper, format_metrics


logger = logging.getLogger(__name__)

# A latent dimension is "active" when its batch-mean KL exceeds this (nats).
ACTIVE_KL_THRESHOLD = 0.01
_ACTIVE_KL_THRESHOLD = ACTIVE_KL_THRESHOLD
# Extra thresholds reported as diagnostics.
ACTIVE_KL_SWEEP_THRESHOLDS = (0.01, 0.05, 0.1, 0.2)


def frac_active_at_threshold(kl_per_dim, threshold: float = ACTIVE_KL_THRESHOLD) -> float:
    """Fraction of latent dims with mean KL above ``threshold``."""
    arr = torch.as_tensor(kl_per_dim, dtype=torch.float32).reshape(-1)
    if arr.numel() == 0:
        return float("nan")
    return float((arr > float(threshold)).sum().item()) / float(arr.numel())


def kl_per_dim_percentiles(kl_per_dim) -> Dict[str, float]:
    """Return common percentiles of a per-dimension KL vector."""
    import numpy as np

    arr = np.asarray(kl_per_dim, dtype=float).reshape(-1)
    if arr.size == 0:
        return {k: float("nan") for k in ("p10", "p25", "p50", "p75", "p90", "mean", "max")}
    return {
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


# ============================================================================
# Loss Scheduler Factory
# ============================================================================
def compute_loss_multiplier(
    epoch: int,
    start_epoch: int,
    end_epoch: int,
    schedule_type: str = "linear",
    direction: str = "up"
) -> float:
    """
    Compute dynamic loss multiplier for a given epoch.

    Args:
        epoch: Current epoch (0-indexed).
        start_epoch: Epoch to begin schedule.
        end_epoch: Epoch to end schedule (exclusive).
        schedule_type: "linear", "sigmoid", or "exponential".
        direction: "up" (0→1) or "down" (1→0).

    Returns:
        Multiplier in [0, 1].
    """
    if epoch < start_epoch:
        return 0.0 if direction == "up" else 1.0
    if epoch >= end_epoch:
        return 1.0 if direction == "up" else 0.0

    progress = (epoch - start_epoch) / max(1, end_epoch - start_epoch)

    if schedule_type == "linear":
        value = progress
    elif schedule_type == "sigmoid":
        # Sigmoid from -6 to +6 (covers ~99.7% of range over progress 0→1)
        value = 1.0 / (1.0 + math.exp(-12 * (progress - 0.5)))
    elif schedule_type == "exponential":
        # Exponential: slow at start, fast at end
        value = progress ** 2
    else:
        value = progress

    if direction == "down":
        value = 1.0 - value

    return float(value)


def apply_loss_schedules(
    epoch: int,
    cfg: dict,
    base_cls_weight: float = 1.0,
    base_divergence_weight: float = 0.1,
) -> tuple:
    """
    Compute dynamic loss weights for current epoch using configured schedules.

    Returns:
        (effective_cls_weight, effective_divergence_weight)
    """
    # Classification warmup (linear): 0 -> base_cls_weight
    cls_warmup_mult = compute_loss_multiplier(
        epoch,
        cfg.get("cls_warmup_start", 0),
        cfg.get("cls_warmup_start", 0) + cfg.get("cls_warmup_epochs", 0),
        schedule_type="linear",
        direction="up"
    )
    effective_cls_weight = cls_warmup_mult * base_cls_weight

    # Generic divergence schedule: 0 -> base_divergence_weight
    divergence_mult = compute_loss_multiplier(
        epoch,
        cfg.get("divergence_warmup_start", 0),
        cfg.get("divergence_warmup_start", 0) + cfg.get("divergence_warmup_epochs", 0),
        schedule_type=cfg.get("divergence_schedule_type", "linear"),
        direction="up"
    )
    effective_divergence_weight = divergence_mult * base_divergence_weight

    return effective_cls_weight, effective_divergence_weight


def _reduce_optional_vector(sum_tensor, count_tensor):
    if sum_tensor is None or count_tensor is None:
        return []

    all_reduce_sum(sum_tensor)
    all_reduce_sum(count_tensor)
    averaged = sum_tensor / count_tensor.clamp_min(1.0)
    return averaged.detach().cpu().tolist()


def _reduce_optional_nested_vectors(sum_tensors, count_tensors):
    reduced = []
    for sum_tensor, count_tensor in zip(sum_tensors, count_tensors):
        all_reduce_sum(sum_tensor)
        all_reduce_sum(count_tensor)
        reduced.append((sum_tensor / count_tensor.clamp_min(1.0)).detach().cpu().tolist())
    return reduced


def supervised_contrastive_loss(z, y, temperature=0.1):
    """
    Supervised contrastive loss.
    z: (B, D) latent representations (use means)
    y: (B,) class labels (binary or multiclass)
    """
    device = z.device
    B = z.size(0)

    z = F.normalize(z, dim=1)
    y = y.view(-1, 1)

    # Similarity matrix
    sim = torch.matmul(z, z.T) / temperature

    # Mask self-similarity (use dtype-safe minimum for AMP/FP16)
    self_mask = torch.eye(B, device=device).bool()
    mask_fill_value = torch.finfo(sim.dtype).min
    sim = sim.masked_fill(self_mask, mask_fill_value)

    # Positive pairs: same class
    pos_mask = (y == y.T) & ~self_mask

    # Log-softmax over rows
    log_prob = F.log_softmax(sim, dim=1)

    # Average over positives
    pos_count = pos_mask.sum(dim=1)
    loss = -(pos_mask * log_prob).sum(dim=1) / pos_count.clamp(min=1)

    return loss.mean()


def masked_recon_loss(pred, target, mask, loss_fn):
    """
    Compute reconstruction loss only over positions where mask == 1.
    Mask should be same shape as pred/target with 1.0 for valid entries.
    Returns zero if there are no valid entries.

    ``loss_fn`` may be a continuous ``nn.Module`` (MSE / SmoothL1) or a
    mutation loss spec dict (``mse`` / ``bce`` / ``weighted_bce`` / ``focal``).
    """
    if mask is None:
        return elementwise_recon_loss(pred, target, loss_fn).mean()
    mask = mask.to(dtype=pred.dtype, device=pred.device)
    # Zero-fill invalid positions so elementwise losses stay finite even when
    # raw targets still contain NaNs (NaN * 0 == NaN otherwise).
    valid = mask.bool()
    safe_pred = torch.where(valid, pred, torch.zeros_like(pred))
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    per_element = elementwise_recon_loss(safe_pred, safe_target, loss_fn)
    masked = per_element * mask
    n_valid = mask.sum()
    if n_valid.item() == 0:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    return masked.sum() / n_valid


def _resolve_recon_loss_fn(omic_name, continuous_loss_fn, cfg):
    """Pick continuous vs mutation recon loss for one modality."""
    cfg = cfg or {}
    if omic_name is not None and is_mutation_omic(omic_name):
        strategy = cfg.get("mutation_recon_loss", "focal")
        return mutation_recon_loss_spec(strategy, cfg)
    return continuous_loss_fn


def sample_z(mean, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mean + eps * std


def resolve_target_mask(y, target_mask=None, task_type="binary"):
    """
    Return a (batch,) bool mask where True means the sample has a labeled target.

    When ``target_mask`` is not given, one-hot rows that sum to zero are treated
    as missing (multiclass only); scalar binary labels need an explicit mask.
    """
    if target_mask is not None:
        mask = target_mask.reshape(-1)
        if mask.dtype != torch.bool:
            mask = mask != 0
        return mask

    if task_type == "regression":
        if y.ndim == 1:
            return ~torch.isnan(y)
        return ~torch.isnan(y).any(dim=1)

    if task_type == "survival":
        # y holds follow-up times; prefer explicit target_mask (already handled above).
        if y.ndim == 1:
            return torch.isfinite(y)
        return torch.isfinite(y).all(dim=1)

    if task_type == "multiclass":
        if y.ndim == 1:
            raise ValueError(
                "target_mask is required for scalar multiclass targets."
            )
        return y.sum(dim=1) > 0

    # binary: one-hot encoding (sum > 0) is unambiguous; scalar 0/1 is not
    if y.ndim >= 2 and y.shape[-1] > 1:
        return y.sum(dim=1) > 0
    raise ValueError(
        "target_mask is required for binary labels stored as scalar 0/1. "
        "Use one-hot encoding with all-zero rows for missing labels, "
        "NaN for missing regression targets, or pass target_mask explicitly."
    )


def _labeled_class_indices(y_masked, task_type):
    """Convert masked targets to integer class indices for contrastive loss."""
    if task_type == "multiclass" or (y_masked.ndim == 2 and y_masked.shape[-1] > 1):
        return y_masked.argmax(dim=1).long()
    return y_masked.reshape(-1).long()


def compute_losses(
    x, x_hat, y, y_hat, means, logvars,
    loss_fns: dict,
    variational: bool, classification: bool, epoch: int,
    masks=None, cfg: dict = None,
    recon_weights: list = None, recon_loss_weight: float = 1.0, cls_loss_weight: float = 1.0,
    divergence_weight: float = 0.1,
    contrastive_loss_weight: float = 0.1, task_type: str = "binary",
    target_mask=None,
):
    """
    Loss computation function for both Train or Val steps.
    If `masks` is provided (list of tensors same shape as inputs), per-omic
    reconstructions are evaluated only over non-masked positions (mask==1).

    A modality is *active* when its input mask has at least one valid entry
    anywhere in the batch. Inactive modalities are excluded from the
    reconstruction average; ``masked_recon_loss`` already averages over all
    valid elements within an active modality.

    ``target_mask`` (batch,) marks labeled samples for classification and
    contrastive losses. When omitted, missing labels are inferred only for
    one-hot multiclass targets (all-zero row).

    Args:
        cfg: Optional config dict with scheduler parameters.
        recon_weights: Optional list of per-omic reconstruction weights (default: equal 1.0).
                      Allows balancing reconstruction loss across modalities.
        recon_loss_weight: Multiplier for reconstruction loss to scale its impact relative to
                        classification and divergence losses (default: 1.0).
        cls_loss_weight: Multiplier for classification loss to increase its impact relative to
                        reconstruction and divergence losses (default: 1.0). Higher values give
                        classification more weight in the combined loss.
    """
    base_cls_weight = cls_loss_weight
    base_divergence_weight = divergence_weight

    # Scheduled weights for training loss (warmup); fixed base weights for selection loss
    if cfg is not None:
        cls_loss_weight, divergence_weight = apply_loss_schedules(
            epoch,
            cfg,
            base_cls_weight=base_cls_weight,
            base_divergence_weight=base_divergence_weight,
        )

    # Reconstruction loss per omic
    masks_iter = masks if masks is not None else [None] * len(x_hat)
    cfg = cfg or {}
    omic_types = cfg.get("omic_types")
    if omic_types is None:
        omic_names = [None] * len(x_hat)
    else:
        if len(omic_types) != len(x_hat):
            raise ValueError(
                f"omic_types length ({len(omic_types)}) must match "
                f"modality count ({len(x_hat)})."
            )
        omic_names = list(omic_types)

    if not (len(x) == len(x_hat) == len(masks_iter)):
        raise ValueError(
            f"Modality count mismatch: len(x)={len(x)}, "
            f"len(x_hat)={len(x_hat)}, len(masks)={len(masks_iter)}"
        )

    recon_losses = []
    active_indices = []
    continuous_recon = loss_fns["recon"]

    for i, (reconstruction, target, mask, omic_name) in enumerate(
        zip(x_hat, x, masks_iter, omic_names)
    ):
        loss_fn = _resolve_recon_loss_fn(omic_name, continuous_recon, cfg)
        if mask is None:
            loss = masked_recon_loss(reconstruction, target, None, loss_fn)
            is_active = True
        else:
            is_active = bool(mask.any().item())
            loss = (
                masked_recon_loss(reconstruction, target, mask, loss_fn)
                if is_active
                else reconstruction.sum() * 0.0
            )

        recon_losses.append(loss)

        if is_active:
            active_indices.append(i)

    if active_indices:
        if recon_weights is None:
            active_losses = [recon_losses[i] for i in active_indices]
            raw_total_recon = torch.stack(active_losses).mean()
        else:
            if len(recon_weights) != len(recon_losses):
                raise ValueError(
                    f"Expected {len(recon_losses)} reconstruction weights, "
                    f"received {len(recon_weights)}."
                )

            weights = torch.as_tensor(
                [recon_weights[i] for i in active_indices],
                dtype=recon_losses[active_indices[0]].dtype,
                device=recon_losses[active_indices[0]].device,
            )

            if torch.any(weights < 0):
                raise ValueError("Reconstruction weights must be non-negative.")

            weight_sum = weights.sum()
            if weight_sum.item() <= 0:
                raise ValueError(
                    "The reconstruction weights of active modalities must sum "
                    "to a positive value."
                )

            active_losses = torch.stack([recon_losses[i] for i in active_indices])
            raw_total_recon = (active_losses * weights).sum() / weight_sum
    else:
        raw_total_recon = sum(
            reconstruction.sum() * 0.0
            for reconstruction in x_hat
        )

    total_recon = recon_loss_weight * raw_total_recon

    # Divergence losses (KL and/or MMD with separate betas)
    if variational:
        masks_iter = masks if masks is not None else [None] * len(means)
        total_kl = torch.tensor(0., device=total_recon.device)
        total_mmd = torch.tensor(0., device=total_recon.device)
        # kl_effective: free-bits-clamped and kl.weight-scaled KL (what enters the loss)
        # kl_unclamped: true analytic KL before any clamp (diagnostic only)
        kl_effective = torch.tensor(0., device=total_recon.device)
        kl_unclamped = torch.tensor(0., device=total_recon.device)
        raw_mmd = torch.tensor(0., device=total_recon.device)
        kl_individual = []
        kl_unclamped_individual = []
        kl_per_dim_individual = []
        kl_active_units_individual = []
        kl_frac_active_individual = []
        kl_frac_live_individual = []
        kl_posterior_abs_mean_individual = []
        kl_posterior_var_individual = []
        mmd_individual = []
        # KL divergence (analytic, per-sample, per-omic, mean over valid)
        if "kl" in loss_fns:
            kl_fn = loss_fns["kl"]
            kl_vals = []
            kl_unclamped_vals = []
            for mean, logvar, mask, xi in zip(means, logvars, masks_iter, x):
                # mask: (batch, features) or (batch,)
                if mask is not None:
                    # valid: (batch,) True if any feature is present
                    valid = mask.sum(dim=1) > 0
                    n_features = int(mask.shape[1]) if mask.dim() > 1 else int(xi.shape[1])
                else:
                    valid = torch.ones(mean.shape[0], dtype=torch.bool, device=mean.device)
                    n_features = int(xi.shape[1])
                n_features = max(n_features, 1)
                if valid.sum() == 0:
                    latent_dim = mean.shape[-1] if mean.dim() > 1 else 1
                    kl_individual.append(torch.tensor(0., device=mean.device))
                    kl_unclamped_individual.append(torch.tensor(0., device=mean.device))
                    kl_per_dim_individual.append(torch.zeros(latent_dim, device=mean.device).detach().cpu())
                    kl_active_units_individual.append(0.0)
                    kl_frac_active_individual.append(0.0)
                    kl_frac_live_individual.append(0.0)
                    kl_posterior_abs_mean_individual.append(0.0)
                    kl_posterior_var_individual.append(1.0)
                    continue

                # --- Loss value: delegate to kl_fn so loss formula stays authoritative ---
                # Reconstruction is a per-feature mean, so the summed KL is divided by
                # the input width D_m to put both terms in per-feature units
                # (kl_normalization="sum" skips the division).
                kl_val = kl_fn(mean[valid], logvar[valid])
                kl_mean = kl_val if not (hasattr(kl_val, 'dim') and kl_val.dim() > 0) else kl_val.mean()
                kl_norm_mode = (cfg or {}).get("kl_normalization", "per_feature")
                kl_mean_normalized = (
                    kl_mean if kl_norm_mode == "sum" else kl_mean / n_features
                )
                kl_vals.append(kl_mean_normalized)
                kl_individual.append(kl_mean_normalized.detach())

                # --- Diagnostic quantities: recompute from raw KL, no clamp applied ---
                # kl_per_dim_unclamped: (valid_batch, latent_dim)
                kl_per_dim_unclamped = -0.5 * (
                    1 + logvar[valid] - mean[valid].pow(2) - logvar[valid].exp()
                )

                # Unclamped total KL per modality (sum over dims, mean over batch, no weight)
                kl_unclamped_scalar = kl_per_dim_unclamped.sum(dim=1).mean()
                kl_unclamped_vals.append(kl_unclamped_scalar.detach())
                kl_unclamped_individual.append(kl_unclamped_scalar.detach())

                # Per-dim unclamped batch-mean for logging -> (latent_dim,)
                kl_per_dim_individual.append(kl_per_dim_unclamped.mean(dim=0).detach().cpu())

                # Active latent units: dims where batch-mean unclamped KL > threshold.
                # Using batch-mean (not per-sample) avoids noise from individual samples
                # and aligns with how collapse is typically defined in the literature.
                kl_per_dim_batch_mean = kl_per_dim_unclamped.mean(dim=0)  # (latent_dim,)
                n_active = float((kl_per_dim_batch_mean > _ACTIVE_KL_THRESHOLD).sum().item())
                frac_active = n_active / max(1, kl_per_dim_batch_mean.shape[0])
                kl_active_units_individual.append(n_active)
                kl_frac_active_individual.append(frac_active)

                # Live-gradient fraction: dims where raw KL exceeds free_bits, so the
                # clamp in KLDivergence is *not* binding and the KL weight still
                # contributes a gradient. When free_bits=0 every active dim is live.
                free_bits = float(getattr(kl_fn, "free_bits", 0.0) or 0.0)
                live_threshold = free_bits if free_bits > 0.0 else _ACTIVE_KL_THRESHOLD
                n_live = float((kl_per_dim_batch_mean > live_threshold).sum().item())
                frac_live = n_live / max(1, kl_per_dim_batch_mean.shape[0])
                kl_frac_live_individual.append(frac_live)

                # Posterior parameter statistics (mean |μ| and mean σ² over batch and dims)
                kl_posterior_abs_mean_individual.append(float(mean[valid].abs().mean().item()))
                kl_posterior_var_individual.append(float(logvar[valid].exp().mean().item()))

            if kl_vals:
                kl_effective = torch.stack(kl_vals).mean()
                kl_unclamped = torch.stack(kl_unclamped_vals).mean()
                total_kl = divergence_weight * kl_effective
            else:
                kl_effective = torch.tensor(0., device=total_recon.device)
                kl_unclamped = torch.tensor(0., device=total_recon.device)
                total_kl = torch.tensor(0., device=total_recon.device)
        else:
            kl_effective = torch.tensor(0., device=total_recon.device)
            kl_unclamped = torch.tensor(0., device=total_recon.device)

        # MMD divergence (per-sample, per-omic, mean over valid)
        if "mmd" in loss_fns:
            mmd_fn = loss_fns["mmd"]
            mmd_vals = []
            for mean, logvar, mask in zip(means, logvars, masks_iter):
                if mask is not None:
                    valid = mask.sum(dim=1) > 0
                else:
                    valid = torch.ones(mean.shape[0], dtype=torch.bool, device=mean.device)
                if valid.sum() == 0:
                    mmd_individual.append(torch.tensor(0., device=mean.device))
                    continue
                z = sample_z(mean[valid], logvar[valid])
                z_prior = torch.randn_like(z)
                mmd = mmd_fn(z, z_prior)
                mmd_mean = mmd.mean()
                mmd_vals.append(mmd_mean)
                mmd_individual.append(mmd_mean.detach())
            if mmd_vals:
                raw_mmd = torch.stack(mmd_vals).mean()
                total_mmd = divergence_weight * raw_mmd
            else:
                raw_mmd = torch.tensor(0., device=total_recon.device)
                total_mmd = torch.tensor(0., device=total_recon.device)

        div_weight = 1.0
    else:
        kl_effective = torch.tensor(0., device=total_recon.device)
        kl_unclamped = torch.tensor(0., device=total_recon.device)
        raw_mmd = torch.tensor(0., device=total_recon.device)
        total_kl = torch.tensor(0., device=total_recon.device)
        total_mmd = torch.tensor(0., device=total_recon.device)
        kl_individual = []
        kl_unclamped_individual = []
        kl_per_dim_individual = []
        kl_active_units_individual = []
        kl_frac_active_individual = []
        kl_frac_live_individual = []
        kl_posterior_abs_mean_individual = []
        kl_posterior_var_individual = []
        mmd_individual = []
        div_weight = 0.0

    # Classification loss with optional warmup scaling
    labeled = resolve_target_mask(y, target_mask=target_mask, task_type=task_type)

    if classification:
        if labeled.any():
            y_hat_masked = y_hat[labeled]
            y_masked = y[labeled]
            if task_type == "multiclass":
                class_targets = y_masked.argmax(dim=1).long()
                raw_cls_loss = loss_fns["cls"](y_hat_masked, class_targets)
            elif task_type == "binary":
                # Keep BCE targets aligned with a single-logit head.
                if y_hat_masked.shape[-1] == 1 and y_masked.ndim == 2 and y_masked.shape[-1] > 1:
                    binary_targets = y_masked[:, -1:].to(dtype=y_hat_masked.dtype)
                else:
                    binary_targets = y_masked.to(dtype=y_hat_masked.dtype)
                    if binary_targets.ndim == 1:
                        binary_targets = binary_targets.unsqueeze(1)
                raw_cls_loss = loss_fns["cls"](y_hat_masked, binary_targets)
            elif task_type == "survival":
                # y holds follow-up times; events come from target_mask's companion
                # integer labels via cfg["survival_events"] when provided, else
                # treat all labeled rows as events (uncensored).
                times = y_masked.reshape(-1).to(dtype=y_hat_masked.dtype)
                events_all = cfg.get("survival_events") if cfg is not None else None
                if events_all is not None:
                    events = events_all.reshape(-1)[labeled].to(dtype=y_hat_masked.dtype)
                else:
                    events = torch.ones_like(times)
                cox_fn = loss_fns.get("cox")
                if cox_fn is None:
                    raise KeyError("LOSS_FUNCTIONS missing 'cox' for task_type=survival")
                raw_cls_loss = cox_fn(y_hat_masked, times, events)
            else:
                raw_cls_loss = loss_fns["cls"](y_hat_masked, y_masked)
        else:
            # Keep graph connectivity for DDP when a rank sees only unlabeled samples.
            raw_cls_loss = y_hat.sum() * 0.0

        cls_loss = raw_cls_loss * cls_loss_weight
    else:
        # Keep graph connectivity when classification head is present but disabled.
        raw_cls_loss = y_hat.sum() * 0.0
        cls_loss = raw_cls_loss

    # Contrastive loss (optional, uses means from all encoders combined)
    raw_contrastive = torch.tensor(0., device=total_recon.device)
    contrastive_loss = torch.tensor(0., device=total_recon.device)
    if classification and "contrastive" in loss_fns and task_type != "survival":
        if means and labeled.any():
            z_combined = torch.cat(means, dim=1)
            z_combined_masked = z_combined[labeled]
            y_masked = y[labeled]
            y_classes = _labeled_class_indices(y_masked, task_type)
            raw_contrastive = supervised_contrastive_loss(
                z_combined_masked, y_classes
            )
            contrastive_loss = raw_contrastive * cls_loss_weight * contrastive_loss_weight

    # Training loss (scheduled weights) vs selection loss (fixed target weights)
    total_loss = total_recon + div_weight * (total_kl + total_mmd) + cls_loss + contrastive_loss

    selection_recon = recon_loss_weight * raw_total_recon
    selection_kl = base_divergence_weight * kl_effective
    selection_mmd = base_divergence_weight * raw_mmd
    selection_cls = base_cls_weight * raw_cls_loss
    selection_contrastive = (
        base_cls_weight * contrastive_loss_weight * raw_contrastive
    )
    selection_total = (
        selection_recon
        + div_weight * (selection_kl + selection_mmd)
        + selection_cls
        + selection_contrastive
    )

    return {
        "total": total_loss,
        "selection_total": selection_total,
        "recon": total_recon,
        "recon_raw": raw_total_recon,
        "recon_individual": recon_losses,
        # kl:           divergence_weight * kl_effective  (enters the training objective)
        # kl_effective: free-bits-clamped, kl.weight-scaled KL averaged over modalities
        # kl_unclamped: true analytic KL before any free-bits clamp (diagnostic)
        "kl": total_kl,
        "kl_effective": kl_effective,
        "kl_unclamped": kl_unclamped,
        "mmd": total_mmd,
        "cls": cls_loss,
        "cls_raw": raw_cls_loss,
        "contrastive": contrastive_loss,
        "kl_individual": kl_individual,
        "kl_unclamped_individual": kl_unclamped_individual,
        # kl_per_dim_individual: unclamped per-dim batch-mean per modality
        "kl_per_dim_individual": kl_per_dim_individual,
        "kl_active_units_individual": kl_active_units_individual,
        "kl_frac_active_individual": kl_frac_active_individual,
        "kl_frac_live_individual": kl_frac_live_individual,
        "kl_posterior_abs_mean_individual": kl_posterior_abs_mean_individual,
        "kl_posterior_var_individual": kl_posterior_var_individual,
        "mmd_individual": mmd_individual,
    }


def train_step(model, batch, device, optimizer, epoch, cfg, loss_fns, scaler):
    """
    Train step function with AMP support.
    """
    *raw_x, y, y_int = batch
    y = y.to(device)
    y_int_dev = y_int.to(device)
    target_mask = (y_int_dev >= 0)
    step_cfg = dict(cfg)
    if step_cfg.get("task_type") == "survival":
        step_cfg["survival_events"] = (y_int_dev > 0).to(dtype=torch.float32)

    x, masks, modality_presence = preprocess_modalities(raw_x, device)

    optimizer.zero_grad()

    amp_enabled = bool(cfg.get("use_amp", True) and device.type == "cuda")
    with autocast(device_type=device.type, enabled=amp_enabled):
        x_hat, y_hat, means, logvars = model(
            x,
            modality_presence=modality_presence,
            feature_masks=masks,
        )
        losses = compute_losses(
            x, x_hat, y, y_hat, means, logvars,
            loss_fns,
            cfg["variational"], cfg["classification"], epoch,
            masks=masks,
            cfg=step_cfg,
            recon_weights=cfg.get("recon_weights", None),
            recon_loss_weight=cfg.get("recon_loss_weight", 1.0),
            cls_loss_weight=cfg.get("cls_loss_weight", 1.0),
            divergence_weight=cfg.get("divergence_target_weight", 0.1),
            contrastive_loss_weight=cfg.get("contrastive_loss_weight", 0.1),
            task_type=cfg.get("task_type", "binary"),
            target_mask=target_mask,
        )

    # Backward pass with GradScaler (handles both AMP and non-AMP cases)
    scaler.scale(losses["total"]).backward()
    scaler.unscale_(optimizer)
    # Optional gradient clipping on the unscaled gradients
    clip_val = cfg.get("clip_grad_norm", 0.0)
    if clip_val and clip_val > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
    scaler.step(optimizer)
    scaler.update()

    return losses


@torch.no_grad()
def val_step(model, batch, device, _optimizer, epoch, cfg, loss_fns):
    """
    Validation step function with AMP support.
    """
    *raw_x, y, y_int = batch
    y = y.to(device)
    y_int_dev = y_int.to(device)
    target_mask = (y_int_dev >= 0)
    step_cfg = dict(cfg)
    if step_cfg.get("task_type") == "survival":
        step_cfg["survival_events"] = (y_int_dev > 0).to(dtype=torch.float32)

    x, masks, modality_presence = preprocess_modalities(raw_x, device)

    amp_enabled = bool(cfg.get("use_amp", True) and device.type == "cuda")
    with autocast(device_type=device.type, enabled=amp_enabled):
        x_hat, y_hat, means, logvars = model(
            x,
            modality_presence=modality_presence,
            feature_masks=masks,
        )
        return compute_losses(
            x, x_hat, y, y_hat, means, logvars,
            loss_fns,
            cfg["variational"], cfg["classification"], epoch,
            masks=masks,
            cfg=step_cfg,
            recon_weights=cfg.get("recon_weights", None),
            recon_loss_weight=cfg.get("recon_loss_weight", 1.0),
            cls_loss_weight=cfg.get("cls_loss_weight", 1.0),
            divergence_weight=cfg.get("divergence_target_weight", 0.1),
            contrastive_loss_weight=cfg.get("contrastive_loss_weight", 0.1),
            task_type=cfg.get("task_type", "binary"),
            target_mask=target_mask,
        )


def run_epoch(model, loader, device, epoch, cfg, optimizer, loss_fns, train=True, scaler=None):
    """
    Epoch runner (shared by train + val)
    """
    model.train() if train else model.eval()

    scalar_names = [
        "total", "selection_total", "recon", "recon_raw",
        "kl", "kl_effective", "kl_unclamped",
        "mmd", "cls", "cls_raw", "contrastive",
    ]
    scalar_sums = {
        name: torch.zeros(1, device=device, dtype=torch.float32)
        for name in scalar_names
    }
    batch_count = torch.zeros(1, device=device, dtype=torch.float32)

    recon_sum = None
    recon_count = None
    kl_sum = None
    kl_count = None
    kl_unclamped_sum = None
    kl_unclamped_count = None
    kl_active_units_sum = None
    kl_active_units_count = None
    kl_frac_active_sum = None
    kl_frac_active_count = None
    kl_frac_live_sum = None
    kl_frac_live_count = None
    kl_posterior_abs_mean_sum = None
    kl_posterior_abs_mean_count = None
    kl_posterior_var_sum = None
    kl_posterior_var_count = None
    mmd_sum = None
    mmd_count = None
    kl_per_dim_sum = []
    kl_per_dim_count = []

    step_fn = train_step if train else val_step

    for batch in loader:
        if train:
            losses = step_fn(model, batch, device, optimizer, epoch, cfg, loss_fns, scaler=scaler)
        else:
            losses = step_fn(model, batch, device, optimizer, epoch, cfg, loss_fns)
        batch_count += 1.0
        for name in scalar_names:
            scalar_sums[name] += losses[name].detach().float().reshape(1)

        if losses["recon_individual"]:
            recon_values = torch.stack([loss.detach().float() for loss in losses["recon_individual"]])
            if recon_sum is None:
                recon_sum = torch.zeros_like(recon_values)
                recon_count = torch.zeros_like(recon_values)
            recon_sum += recon_values
            recon_count += 1.0

        if losses["kl_individual"]:
            kl_values = torch.stack([loss.detach().float() for loss in losses["kl_individual"]])
            if kl_sum is None:
                kl_sum = torch.zeros_like(kl_values)
                kl_count = torch.zeros_like(kl_values)
            kl_sum += kl_values
            kl_count += 1.0

        if losses["mmd_individual"]:
            mmd_values = torch.stack([loss.detach().float() for loss in losses["mmd_individual"]])
            if mmd_sum is None:
                mmd_sum = torch.zeros_like(mmd_values)
                mmd_count = torch.zeros_like(mmd_values)
            mmd_sum += mmd_values
            mmd_count += 1.0

        if losses.get("kl_per_dim_individual"):
            for omic_idx, values in enumerate(losses["kl_per_dim_individual"]):
                values = values.to(device=device, dtype=torch.float32)
                if omic_idx >= len(kl_per_dim_sum):
                    kl_per_dim_sum.append(torch.zeros_like(values))
                    kl_per_dim_count.append(torch.zeros_like(values))
                kl_per_dim_sum[omic_idx] += values
                kl_per_dim_count[omic_idx] += 1.0

        if losses.get("kl_unclamped_individual"):
            kl_unc_values = torch.stack(
                [v.detach().float() for v in losses["kl_unclamped_individual"]]
            )
            if kl_unclamped_sum is None:
                kl_unclamped_sum = torch.zeros_like(kl_unc_values)
                kl_unclamped_count = torch.zeros_like(kl_unc_values)
            kl_unclamped_sum += kl_unc_values
            kl_unclamped_count += 1.0

        if losses.get("kl_active_units_individual"):
            values = torch.tensor(
                losses["kl_active_units_individual"], dtype=torch.float32, device=device
            )
            if kl_active_units_sum is None:
                kl_active_units_sum = torch.zeros_like(values)
                kl_active_units_count = torch.zeros_like(values)
            kl_active_units_sum += values
            kl_active_units_count += 1.0

        if losses.get("kl_frac_active_individual"):
            values = torch.tensor(
                losses["kl_frac_active_individual"], dtype=torch.float32, device=device
            )
            if kl_frac_active_sum is None:
                kl_frac_active_sum = torch.zeros_like(values)
                kl_frac_active_count = torch.zeros_like(values)
            kl_frac_active_sum += values
            kl_frac_active_count += 1.0

        if losses.get("kl_frac_live_individual"):
            values = torch.tensor(
                losses["kl_frac_live_individual"], dtype=torch.float32, device=device
            )
            if kl_frac_live_sum is None:
                kl_frac_live_sum = torch.zeros_like(values)
                kl_frac_live_count = torch.zeros_like(values)
            kl_frac_live_sum += values
            kl_frac_live_count += 1.0

        if losses.get("kl_posterior_abs_mean_individual"):
            values = torch.tensor(
                losses["kl_posterior_abs_mean_individual"], dtype=torch.float32, device=device
            )
            if kl_posterior_abs_mean_sum is None:
                kl_posterior_abs_mean_sum = torch.zeros_like(values)
                kl_posterior_abs_mean_count = torch.zeros_like(values)
            kl_posterior_abs_mean_sum += values
            kl_posterior_abs_mean_count += 1.0

        if losses.get("kl_posterior_var_individual"):
            values = torch.tensor(
                losses["kl_posterior_var_individual"], dtype=torch.float32, device=device
            )
            if kl_posterior_var_sum is None:
                kl_posterior_var_sum = torch.zeros_like(values)
                kl_posterior_var_count = torch.zeros_like(values)
            kl_posterior_var_sum += values
            kl_posterior_var_count += 1.0

    all_reduce_sum(batch_count)
    for name in scalar_names:
        all_reduce_sum(scalar_sums[name])

    avg = {
        name: float((scalar_sums[name] / batch_count.clamp_min(1.0)).item())
        for name in scalar_names
    }

    avg["ind_recon"] = _reduce_optional_vector(recon_sum, recon_count)
    avg["ind_kl"] = _reduce_optional_vector(kl_sum, kl_count) if cfg["variational"] else []
    avg["ind_kl_per_dim"] = _reduce_optional_nested_vectors(kl_per_dim_sum, kl_per_dim_count) if cfg["variational"] else []
    avg["ind_mmd"] = _reduce_optional_vector(mmd_sum, mmd_count) if cfg["variational"] else []

    # Diagnostic KL metrics (populated only when variational=True and divergence_mode='kl')
    avg["ind_kl_unclamped"] = _reduce_optional_vector(kl_unclamped_sum, kl_unclamped_count) if cfg["variational"] else []
    avg["ind_kl_active_units"] = _reduce_optional_vector(kl_active_units_sum, kl_active_units_count) if cfg["variational"] else []
    avg["ind_kl_frac_active"] = _reduce_optional_vector(kl_frac_active_sum, kl_frac_active_count) if cfg["variational"] else []
    avg["ind_kl_frac_live"] = _reduce_optional_vector(kl_frac_live_sum, kl_frac_live_count) if cfg["variational"] else []
    avg["ind_kl_posterior_abs_mean"] = _reduce_optional_vector(kl_posterior_abs_mean_sum, kl_posterior_abs_mean_count) if cfg["variational"] else []
    avg["ind_kl_posterior_var"] = _reduce_optional_vector(kl_posterior_var_sum, kl_posterior_var_count) if cfg["variational"] else []

    return avg


def _run_epoch_callback(epoch_callback, *, epoch, model, val_loader, device, train_metrics, val_metrics):
    """Invoke ``epoch_callback`` on rank 0 under DDP and sync abort to all ranks."""
    abort_flag = torch.zeros(1, device=device, dtype=torch.int32)
    callback_error = [None]

    if not is_distributed_active() or dist.get_rank() == 0:
        try:
            epoch_callback(
                epoch=epoch,
                model=model,
                val_loader=val_loader,
                device=device,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
            )
        except Exception as exc:
            callback_error[0] = exc
            abort_flag[0] = 1

    if is_distributed_active():
        dist.broadcast(abort_flag, src=0)

    if abort_flag.item() == 1:
        if callback_error[0] is not None:
            raise callback_error[0]
        raise RuntimeError("Epoch callback aborted on rank 0")


def selection_checkpoint_eligible(epoch: int, warmup_epochs: int) -> bool:
    """True once divergence warmup has finished and selection_total is comparable."""
    return int(epoch) >= int(warmup_epochs)


def train_model(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    epochs: int,
    device: torch.device,
    variational: bool,
    classification: bool,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    early_stopper: EarlyStopper,
    early_stop_warmup_epochs: int = 0,
    use_amp: bool = True,
    cls_warmup_start: int = 0,
    cls_warmup_epochs: int = 3,
    recon_loss_weight: float = 1.0,
    recon_loss_type: str = "mse",
    cls_loss_weight: float = 3.0,
    contrastive_loss_weight: float = 0.1,
    divergence_warmup_start: int = 0,
    divergence_warmup_epochs: int = 30,
    divergence_target_weight: float = 0.1,
    divergence_schedule_type: str = "linear",
    kl_free_bits: float = 0.2,
    divergence_mode: str = 'kl',
    kl_normalization: str = "per_feature",
    clip_grad_norm: float = 1.0,
    recon_weights: list = None,
    task_type: str = "binary",
    epoch_callback=None,
    scheduler_warmup_epochs: int = 0,
    metric_val_loader=None,
    omic_types: list = None,
    mutation_recon_loss: str = "focal",
    mutation_pos_weight: float = None,
    mutation_focal_gamma: float = 2.0,
    mutation_focal_alpha: float = -1.0,
    early_stop_metric: str = "selection_total",
):
    """Train an ``XVAEClassifierWrapper``; return (train logs, val logs, best epoch, best value).

    Args:
        epoch_callback: called after every epoch as ``epoch_callback(epoch, model,
            val_loader, device, train_metrics, val_metrics)``; used for checkpoint
            selection. Exceptions propagate.
        metric_val_loader: validation loader for ``epoch_callback`` (default ``val_loader``).
        early_stop_warmup_epochs: epochs before early stopping is checked.
        cls_warmup_start, cls_warmup_epochs: linear ramp of the task-loss weight.
        divergence_warmup_start, divergence_warmup_epochs, divergence_schedule_type:
            ramp of the KL weight up to ``divergence_target_weight``.
        kl_free_bits: minimum KL per latent dimension (nats).
        clip_grad_norm: gradient-norm clip (0 disables).
        omic_types: modality names, used to pick the mutation reconstruction loss.
        mutation_recon_loss: mse, bce, weighted_bce or focal.
        mutation_pos_weight: n_neg / n_pos of the fit fold (weighted_bce).
        mutation_focal_gamma, mutation_focal_alpha: focal-loss parameters
            (alpha < 0 is resolved from the fit-fold prevalence upstream).
    """

    # Build loss functions dynamically based on divergence mode
    from chiomics.learning.losses import KLDivergence, MMDLoss

    if recon_loss_type == "smooth_l1":
        recon_loss_fn = torch.nn.SmoothL1Loss()
    else:
        recon_loss_fn = torch.nn.MSELoss()

    loss_fns = {
        "recon": recon_loss_fn,
    }

    if task_type == "multiclass":
        loss_fns["cls"] = torch.nn.CrossEntropyLoss()
    elif task_type == "regression":
        loss_fns["cls"] = torch.nn.MSELoss()
    elif task_type == "survival":
        # CoxPHLoss is keyed separately; keep a BCE placeholder unused for survival.
        loss_fns["cls"] = LOSS_FUNCTIONS.get("cls", torch.nn.BCEWithLogitsLoss())
        loss_fns["cox"] = LOSS_FUNCTIONS.get("cox", CoxPHLoss())
    else:
        loss_fns["cls"] = LOSS_FUNCTIONS.get("cls", torch.nn.BCEWithLogitsLoss())

    if variational:
        if divergence_mode == "kl":
            loss_fns["kl"] = KLDivergence(weight=1.0)
            if kl_free_bits > 0.0:
                loss_fns["kl"].free_bits = kl_free_bits
        elif divergence_mode == "mmd":
            loss_fns["mmd"] = MMDLoss()
        elif divergence_mode != "none":
            raise ValueError(
                f"Unsupported divergence_mode='{divergence_mode}'. Expected one of: 'kl', 'mmd', 'none'."
            )

    # Enable contrastive loss if weight > 0 and classification is enabled
    if contrastive_loss_weight > 0.0 and classification:
        loss_fns["contrastive"] = True  # Marker to enable contrastive loss calculation

    cfg = {
        "variational": variational,
        "classification": classification,
        "task_type": task_type,
        "cls_warmup_start": cls_warmup_start,
        "cls_warmup_epochs": cls_warmup_epochs,
        "recon_loss_weight": recon_loss_weight,
        "cls_loss_weight": cls_loss_weight,
        "contrastive_loss_weight": contrastive_loss_weight,
        "divergence_warmup_start": divergence_warmup_start,
        "divergence_warmup_epochs": divergence_warmup_epochs,
        "divergence_target_weight": divergence_target_weight,
        "divergence_schedule_type": divergence_schedule_type,
        "kl_normalization": kl_normalization,
        "clip_grad_norm": clip_grad_norm,
        "recon_weights": recon_weights,
        "use_amp": use_amp,
        "omic_types": list(omic_types) if omic_types is not None else None,
        "mutation_recon_loss": mutation_recon_loss,
        "mutation_pos_weight": mutation_pos_weight,
        "mutation_focal_gamma": mutation_focal_gamma,
        "mutation_focal_alpha": mutation_focal_alpha,
    }

    if cls_warmup_epochs > 0 or cls_warmup_start > 0:
        logger.info(f"Classification warmup configured: start={cls_warmup_start}, epochs={cls_warmup_epochs}")

    if recon_loss_weight != 1.0:
        logger.info(f"Reconstruction loss weight: {recon_loss_weight}x (scales impact relative to classification/divergence)")

    logger.info("Reconstruction loss type: %s", recon_loss_type)
    if omic_types is not None and any(is_mutation_omic(name) for name in omic_types):
        logger.info(
            "Mutation recon loss: %s (pos_weight=%s, focal_gamma=%s, focal_alpha=%s)",
            mutation_recon_loss,
            mutation_pos_weight,
            mutation_focal_gamma,
            mutation_focal_alpha,
        )

    if cls_loss_weight != 1.0:
        logger.info(f"Classification loss weight: {cls_loss_weight}x (scales impact relative to recon/divergence)")

    if variational and (divergence_warmup_epochs > 0 or divergence_warmup_start > 0):
        logger.info(
            "Divergence warmup configured: mode=%s, start=%s, epochs=%s, target_weight=%s, schedule=%s",
            divergence_mode,
            divergence_warmup_start,
            divergence_warmup_epochs,
            divergence_target_weight,
            divergence_schedule_type,
        )

    if variational and kl_free_bits > 0.0:
        logger.info(f"KL free bits enabled: {kl_free_bits} nats per latent dim")

    if recon_weights is not None:
        logger.info(f"Per-omic reconstruction weights: {recon_weights}")

    # Initialize GradScaler for AMP if using CUDA and AMP is enabled
    scaler = GradScaler(
        device.type,
        enabled=(use_amp and device.type == "cuda"),
    )
    if use_amp and device.type == "cuda":
        logger.info("Using Automatic Mixed Precision (AMP) for memory efficiency.")
    elif use_amp and device.type != "cuda":
        logger.info("AMP requested but not available on CPU device; running in full precision.")
    else:
        logger.info("AMP disabled; running in full precision.")

    # Logs
    train_log = defaultdict(list)
    val_log = defaultdict(list)
    best_val_selection_total = float("inf")
    best_epoch = -1
    best_state_dict = None
    monitor_name = str(early_stop_metric or "selection_total")

    def _monitor_value(metrics: dict) -> float:
        if monitor_name == "val_cls":
            if metrics.get("cls_raw") is not None:
                return float(metrics["cls_raw"])
            return float(metrics["cls"])
        if monitor_name == "val_recon":
            if metrics.get("recon_raw") is not None:
                return float(metrics["recon_raw"])
            return float(metrics["recon"])
        return float(metrics["selection_total"])

    train_sampler = train_loader.sampler if isinstance(train_loader.sampler, DistributedSampler) else None
    val_sampler = val_loader.sampler if isinstance(val_loader.sampler, DistributedSampler) else None

    pbar = tqdm(range(epochs), desc="Training", disable=(is_distributed_active() and not torch.distributed.get_rank() == 0))

    for epoch in pbar:
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if val_sampler is not None:
            val_sampler.set_epoch(epoch)

        # Train
        train_metrics = run_epoch(
            model, train_loader, device, epoch, cfg,
            optimizer, loss_fns, train=True, scaler=scaler
        )

        # Validation
        val_metrics = run_epoch(
            model, val_loader, device, epoch, cfg,
            optimizer, loss_fns, train=False
        )

        # Store logs
        for k, v in train_metrics.items():
            train_log[k].append(v)
        for k, v in val_metrics.items():
            val_log[k].append(v)

        # Track best checkpoint for restore. With monitor_name == "none" keep the
        # latest eligible snapshot so a fixed-length run still has a restore point.
        if monitor_name == "none":
            if selection_checkpoint_eligible(epoch, early_stop_warmup_epochs):
                best_val_selection_total = float(val_metrics["selection_total"])
                best_epoch = epoch
                best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }
        else:
            current_val_selection = _monitor_value(val_metrics)
            if (
                selection_checkpoint_eligible(epoch, early_stop_warmup_epochs)
                and current_val_selection < best_val_selection_total
            ):
                best_val_selection_total = current_val_selection
                best_epoch = epoch
                best_state_dict = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }

        stopper_enabled = getattr(early_stopper, "enabled", True) and monitor_name != "none"
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # The plateau scheduler ignores epochs before scheduler_warmup_epochs.
            if stopper_enabled and epoch >= int(scheduler_warmup_epochs):
                scheduler.step(_monitor_value(val_metrics))
        else:
            scheduler.step()
        if stopper_enabled and epoch >= int(early_stop_warmup_epochs):
            early_stopper(_monitor_value(val_metrics))

        pbar.set_postfix({
            **format_metrics(train_metrics, "train_", ".3f"),
            **format_metrics(val_metrics, "val_", ".3f"),
        })

        # Checkpoint selection hook; exceptions propagate.
        if epoch_callback is not None:
            callback_val_loader = (
                metric_val_loader if metric_val_loader is not None else val_loader
            )
            _run_epoch_callback(
                epoch_callback,
                epoch=epoch,
                model=model,
                val_loader=callback_val_loader,
                device=device,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
            )

        if stopper_enabled and early_stopper.early_stop:
            logger.info("Early stopping triggered.")
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        logger.info(
            "Restored best model from epoch %s (monitor=%s value=%.6f).",
            best_epoch + 1,
            monitor_name,
            best_val_selection_total,
        )
    else:
        logger.warning("No best model snapshot was captured during training.")

    best_epoch_one_based = (best_epoch + 1) if best_epoch >= 0 else float("nan")
    return train_log, val_log, best_epoch_one_based, best_val_selection_total
