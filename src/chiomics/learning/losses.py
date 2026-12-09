"""KL divergence (with free bits), MMD and Cox losses."""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class KLDivergence(nn.Module):
    def __init__(self, weight: float = 1.0, free_bits: float = 0.0):
        """
        Initialize the KL Divergence loss.

        Parameters:
        - weight: A scalar weight for the KL loss (default is 1.0).
        - free_bits: Minimum *batch-mean* KL per latent dimension in nats
                     (default 0.0, no clamping). Typical values: 0.1 - 0.25.
        """
        super(KLDivergence, self).__init__()
        self.weight = weight
        self.free_bits = free_bits

    def forward(self, mean, logvar):
        """
        Compute the KL Divergence loss between the learned distribution
        and a standard normal distribution.

        Parameters:
        - mean: (batch, latent_dim) The mean of the latent distribution.
        - logvar: (batch, latent_dim) The logarithm of the variance of the latent distribution.

        Returns:
        - KL divergence loss (scalar).
        """
        # KL per-dimension: (batch, latent_dim)
        kl_per_dim = -0.5 * (1 + logvar - mean.pow(2) - logvar.exp())

        # Kingma free-bits: clamp the *batch-mean* KL of each latent dim so
        # the penalty is silent until that dimension carries more than
        # ``free_bits`` nats on average. Clamping each (sample, dim) instead
        # floors every sample independently and can zero the KL gradient
        # even when the batch-mean is below the floor.
        if self.free_bits > 0.0:
            kl_dim_mean = kl_per_dim.mean(dim=0)
            return self.weight * torch.clamp(kl_dim_mean, min=self.free_bits).sum()

        kl_per_sample = torch.sum(kl_per_dim, dim=1)
        return self.weight * torch.mean(kl_per_sample)


class MMDLoss(nn.Module):
    def __init__(self, sigma=1.0):
        super().__init__()
        self.sigma = sigma

    def rbf_kernel(self, x, y):
        x_norm = (x ** 2).sum(dim=1, keepdim=True)
        y_norm = (y ** 2).sum(dim=1, keepdim=True)
        dist = x_norm + y_norm.T - 2 * x @ y.T
        return torch.exp(-dist / (2 * self.sigma ** 2))

    def forward(self, z, z_prior):
        k_zz = self.rbf_kernel(z, z)
        k_pp = self.rbf_kernel(z_prior, z_prior)
        k_zp = self.rbf_kernel(z, z_prior)
        return k_zz.mean() + k_pp.mean() - 2 * k_zp.mean()


class CoxPHLoss(nn.Module):
    """Negative partial log-likelihood for a Cox proportional-hazards model.

    Expects ``risk`` logits of shape ``(N,)`` or ``(N, 1)``, event indicators
    ``event`` in {0, 1}, and follow-up ``time`` (higher = longer survival).
    Ties are handled with the Breslow approximation (shared risk set).
    """

    def forward(self, risk, time, event):
        risk = risk.reshape(-1)
        # ``logcumsumexp_backward`` is not implemented for fp16/bf16, so under
        # AMP we must compute the Cox partial likelihood in float32.
        risk = risk.float()
        time = time.reshape(-1).to(dtype=torch.float32)
        event = event.reshape(-1).to(dtype=torch.float32)

        # Sort by decreasing time so risk sets are prefixes.
        order = torch.argsort(time, descending=True)
        risk = risk[order]
        event = event[order]

        if event.sum() <= 0:
            return risk.sum() * 0.0

        log_cumsum = torch.logcumsumexp(risk, dim=0)
        loss = -((risk - log_cumsum) * event).sum() / event.sum().clamp_min(1.0)
        return loss


MUTATION_RECON_STRATEGIES = frozenset({"mse", "bce", "weighted_bce", "focal"})


def focal_loss_with_logits(pred, target, gamma: float = 2.0, alpha: float = 0.25):
    """Elementwise focal loss on logits (same shape as ``pred`` / ``target``)."""
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    p = torch.sigmoid(pred)
    p_t = p * target + (1.0 - p) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return alpha_t * (1.0 - p_t).pow(gamma) * bce


def mutation_recon_loss_spec(strategy: str, cfg: Optional[Dict[str, Any]] = None) -> dict:
    """Build an elementwise recon loss spec for a mutation modality."""
    cfg = cfg or {}
    strategy = str(strategy).lower()
    if strategy not in MUTATION_RECON_STRATEGIES:
        raise ValueError(
            f"Unsupported mutation_recon_loss={strategy!r}. "
            f"Expected one of: {sorted(MUTATION_RECON_STRATEGIES)}."
        )
    if strategy == "mse":
        return {"type": "mse"}
    if strategy == "bce":
        return {"type": "bce"}
    if strategy == "weighted_bce":
        pos_weight = cfg.get("mutation_pos_weight")
        if pos_weight is None:
            raise ValueError(
                "mutation_recon_loss='weighted_bce' requires cfg['mutation_pos_weight'] "
                "(train-fold n_neg / n_pos)."
            )
        return {"type": "weighted_bce", "pos_weight": float(pos_weight)}
    return {
        "type": "focal",
        "gamma": float(cfg.get("mutation_focal_gamma", 2.0)),
        "alpha": _resolved_focal_alpha(cfg),
    }


def _resolved_focal_alpha(cfg: Dict[str, Any]) -> float:
    alpha = float(cfg.get("mutation_focal_alpha", 0.5))
    if alpha < 0.0:
        raise ValueError(
            "mutation_focal_alpha < 0 must be resolved to 1 - prevalence "
            "before building the focal loss (see run_single_fold)."
        )
    return alpha


def elementwise_recon_loss(pred, target, loss_spec):
    """Per-element reconstruction loss.

    ``loss_spec`` is either a continuous ``nn.Module`` (MSE / SmoothL1) or a
    dict with a ``type`` key among ``mse``, ``bce``, ``weighted_bce``, ``focal``.
    """
    if isinstance(loss_spec, dict):
        kind = str(loss_spec["type"]).lower()
        if kind == "mse":
            return F.mse_loss(pred, target, reduction="none")
        if kind == "bce":
            return F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        if kind == "weighted_bce":
            pos_weight = loss_spec.get("pos_weight")
            if pos_weight is None:
                raise ValueError("weighted_bce requires pos_weight in loss_spec.")
            pw = torch.as_tensor(pos_weight, dtype=pred.dtype, device=pred.device)
            return F.binary_cross_entropy_with_logits(
                pred, target, reduction="none", pos_weight=pw
            )
        if kind == "focal":
            return focal_loss_with_logits(
                pred,
                target,
                gamma=float(loss_spec.get("gamma", 2.0)),
                alpha=float(loss_spec.get("alpha", 0.25)),
            )
        raise ValueError(f"Unsupported recon loss type={kind!r}.")

    if isinstance(loss_spec, torch.nn.SmoothL1Loss):
        return F.smooth_l1_loss(
            pred, target, reduction="none", beta=loss_spec.beta
        )
    return F.mse_loss(pred, target, reduction="none")
