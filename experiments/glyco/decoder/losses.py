"""Losses of the factorized decoder.

Most glycoforms are missing because they were below the detection limit, so
missingness is informative. Two heads are trained jointly: a detection head on
every candidate (sample, site, glycan) cell, and a value head (within-site
centred abundance) on cells that were detected and have enough support at their
site. A variational context adds a KL term with free bits and warm-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from chiomics.learning.losses import KLDivergence
from chiomics.learning.train import masked_recon_loss


@dataclass
class GlycoLossWeights:
    detection_weight: float = 1.0
    value_weight: float = 1.0
    context_recon_weight: float = 1.0
    domain_adversary_weight: float = 0.0  # 0 disables the ablation
    detection_pos_weight: Optional[float] = None  # e.g. (1 - detected_frac) / detected_frac
    # Effective KL weight for this epoch (already includes warmup schedule).
    # 0 disables the KL term (non-variational or pre-warmup).
    divergence_weight: float = 0.0
    kl_free_bits: float = 0.0


def detection_loss(
    detection_logit: torch.Tensor,
    detected: torch.Tensor,
    pos_weight: Optional[float] = None,
) -> torch.Tensor:
    """BCE over every candidate cell the assay searched for (not just observed ones).

    This is the piece that makes the model MNAR-aware: it explicitly learns
    *when* a glycoform tends to be undetectable, rather than silently
    dropping that information the way plain masking would.
    """
    target = detected.to(dtype=detection_logit.dtype)
    weight = None
    if pos_weight is not None:
        weight = torch.as_tensor(pos_weight, dtype=detection_logit.dtype, device=detection_logit.device)
    return F.binary_cross_entropy_with_logits(detection_logit, target, pos_weight=weight)


def value_loss(
    value_pred: torch.Tensor,
    value_target: torch.Tensor,
    usable_mask: torch.Tensor,
    loss_type: str = "mse",
) -> torch.Tensor:
    """Regression loss on within-site-centered composition, observed cells only.

    ``usable_mask`` should already exclude both undetected cells and cells
    whose site had too little within-site support to center meaningfully
    (``GlycoLongTable.usable_mask``); values at masked-out rows may be NaN
    and must not reach the loss unguarded.
    """
    if usable_mask.sum() == 0:
        return value_pred.sum() * 0.0
    pred = value_pred[usable_mask]
    target = value_target[usable_mask]
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(pred, target)
    return F.mse_loss(pred, target)


def domain_adversary_loss(cohort_logits: torch.Tensor, cohort_labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for the cohort adversary; gradient reversal happens in
    ``model.CohortAdversary`` so this is a plain CE."""
    return F.cross_entropy(cohort_logits, cohort_labels)


def context_kl_loss(
    means: List[torch.Tensor],
    logvars: List[torch.Tensor],
    modality_presence: Optional[torch.Tensor] = None,
    free_bits: float = 0.0,
) -> torch.Tensor:
    """Per-omic KL to N(0, I), averaged over modalities with ≥1 valid sample.

    Mirrors the KL branch of ``chiomics.learning.train.compute_losses``:
    free-bits clamp via ``KLDivergence``, then mean over omics that have at
    least one present sample in the batch. ``modality_presence`` is
    ``[n_samples, n_modalities]`` (1 = observed).
    """
    kl_fn = KLDivergence(weight=1.0, free_bits=free_bits)
    kl_vals = []
    for i, (mean, logvar) in enumerate(zip(means, logvars)):
        if modality_presence is not None:
            valid = modality_presence[:, i] > 0
        else:
            valid = torch.ones(mean.shape[0], dtype=torch.bool, device=mean.device)
        if valid.sum() == 0:
            continue
        kl_val = kl_fn(mean[valid], logvar[valid])
        kl_mean = kl_val if not (hasattr(kl_val, "dim") and kl_val.dim() > 0) else kl_val.mean()
        kl_vals.append(kl_mean)
    if not kl_vals:
        return means[0].sum() * 0.0
    return torch.stack(kl_vals).mean()


def compute_glyco_losses(
    detection_logit: torch.Tensor,
    value_pred: torch.Tensor,
    detected: torch.Tensor,
    value_target: torch.Tensor,
    usable_mask: torch.Tensor,
    weights: GlycoLossWeights,
    context_recon: Optional[list] = None,
    context_x: Optional[list] = None,
    context_masks: Optional[list] = None,
    cohort_logits: Optional[torch.Tensor] = None,
    cohort_labels: Optional[torch.Tensor] = None,
    value_loss_type: str = "mse",
    means: Optional[List[torch.Tensor]] = None,
    logvars: Optional[List[torch.Tensor]] = None,
    modality_presence: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Aggregate all glyco loss terms into a single dict with a 'total' key.

    Mirrors the shape of ``chiomics.learning.train.compute_losses`` (a
    dict of named components plus 'total') so downstream logging /
    result-saving code follows the same convention across both training
    loops, even though the two loops are otherwise independent.
    """
    det_loss = detection_loss(detection_logit, detected, weights.detection_pos_weight)
    val_loss = value_loss(value_pred, value_target, usable_mask, value_loss_type)

    total = weights.detection_weight * det_loss + weights.value_weight * val_loss

    out = {
        "total": total,
        "detection": det_loss.detach(),
        "value": val_loss.detach(),
    }

    if context_recon is not None and context_x is not None:
        masks_iter = context_masks if context_masks is not None else [None] * len(context_x)
        recon_losses = []
        for pred, target, mask in zip(context_recon, context_x, masks_iter):
            if mask is None:
                recon_losses.append(F.mse_loss(pred, target))
            elif bool(mask.any().item()):
                recon_losses.append(masked_recon_loss(pred, target, mask, torch.nn.MSELoss()))
        if recon_losses:
            context_recon_loss = torch.stack(recon_losses).mean()
            total = total + weights.context_recon_weight * context_recon_loss
            out["context_recon"] = context_recon_loss.detach()

    if (
        weights.divergence_weight > 0
        and means is not None
        and logvars is not None
        and len(means) > 0
    ):
        kl_loss = context_kl_loss(
            means, logvars,
            modality_presence=modality_presence,
            free_bits=weights.kl_free_bits,
        )
        total = total + weights.divergence_weight * kl_loss
        out["kl"] = kl_loss.detach()

    if weights.domain_adversary_weight > 0 and cohort_logits is not None and cohort_labels is not None:
        adv_loss = domain_adversary_loss(cohort_logits, cohort_labels)
        total = total + weights.domain_adversary_weight * adv_loss
        out["domain_adversary"] = adv_loss.detach()

    out["total"] = total
    return out
