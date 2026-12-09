"""Fusion operators.

Every operator maps latents ``[B, M, D]`` and a modality mask ``[B, M]``
(1 = present) to a fused vector ``[B, D_out]``. Absent modalities never
contribute, and a row with no present modality fuses to zero. Distribution-level
operators (``distribution_fusion = True``) also receive the posterior means and
log-variances.
"""

from contextlib import contextmanager
from typing import Tuple

import torch
import torch.nn as nn

from chiomics.learning.layers import CustomTransformerEncoder, CustomTransformerEncoderLayer

# Dropout of the joint block G, shared by ``concat_mlp`` and the ``joint_mlp`` head.
JOINT_BLOCK_DROPOUT = 0.2
# Seed offsets for the projection P, joint block G and head C. Equal offsets in
# fusion and head make both placement arms start from identical weights.
INIT_SEED_OFFSET_P = 101
INIT_SEED_OFFSET_G = 202
INIT_SEED_OFFSET_C = 303


@contextmanager
def seeded_init(seed):
    """Build modules from a private CPU RNG stream (no effect when seed is None).

    The global RNG state is restored on exit, so modules built inside do not
    shift the initialisation of anything constructed afterwards.
    """
    if seed is None:
        yield
        return
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        yield


def _offset_seed(seed, offset):
    return None if seed is None else int(seed) + int(offset)


def _prepare_modality_mask(modality_mask, latents):
    """Normalize optional [B, M] mask to match latents on device/dtype.

    ``latents`` may be ``[B, M, D]`` (standard) or ``[B, M]`` (score vectors).
    """
    if modality_mask is None:
        return None
    if latents.ndim == 2:
        B, M = latents.shape
    elif latents.ndim >= 3:
        B, M = latents.shape[0], latents.shape[1]
    else:
        raise ValueError(f"Expected latents with ndim>=2, got shape {tuple(latents.shape)}")
    mask = modality_mask.to(device=latents.device)
    if mask.dtype == torch.bool:
        mask = mask.float()
    else:
        mask = mask.float()
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(B, -1)
    if mask.shape != (B, M):
        raise ValueError(
            f"modality_mask must be [B, M]=[{B}, {M}], got {tuple(mask.shape)}"
        )
    return mask


def _expand_mask(mask, latents):
    return mask.unsqueeze(-1).to(dtype=latents.dtype)


def _attention_score_mask(modality_mask, latents):
    """Presence mask for attention; all-absent rows expose one safe zero slot."""
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return None
    all_absent = mask.sum(dim=1) == 0
    if not all_absent.any():
        return mask
    safe_mask = mask.clone()
    safe_mask[all_absent, 0] = 1.0
    return safe_mask


def _prepare_attention_inputs(latents, modality_mask):
    """
    Ensure every batch row has at least one key visible to attention.

    For rows with no present modalities, temporarily unmasks index 0 with a
    zero-valued token so softmax attention stays numerically defined.

    Returns:
        safe_latents: tensor fed to attention
        key_padding_mask: bool mask for attention (or None)
        original_mask: unmodified [B, M] mask for post-attention masking
    """
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return latents, None, None

    score_mask = _attention_score_mask(modality_mask, latents)
    if score_mask is mask:
        return latents, mask == 0, mask

    safe_latents = latents.clone()
    all_absent = mask.sum(dim=1) == 0
    safe_latents[all_absent, 0] = 0.0
    return safe_latents, score_mask == 0, mask


def _mask_sequence_latents_where(latents, modality_mask):
    """Zero absent sequence positions without nan * 0 in autograd."""
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return latents
    present = _expand_mask(mask, latents) > 0
    return torch.where(present, latents, torch.zeros_like(latents))


def masked_sum_latents(latents, modality_mask, dim=1):
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return torch.sum(latents, dim=dim)
    return (latents * _expand_mask(mask, latents)).sum(dim=dim)


def masked_mean_latents(latents, modality_mask, dim=1, eps=1e-8):
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return torch.mean(latents, dim=dim)
    weights = _expand_mask(mask, latents)
    summed = (latents * weights).sum(dim=dim)
    count = weights.sum(dim=dim).clamp_min(eps)
    return summed / count


def masked_prod_latents(latents, modality_mask, dim=1):
    """Element-wise product over present modalities; absent act as identity."""
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return torch.prod(latents, dim=dim)
    present = _expand_mask(mask, latents) > 0
    identity = torch.ones_like(latents)
    combined = torch.where(present, latents, identity)
    return torch.prod(combined, dim=dim)


def masked_max_latents(latents, modality_mask, dim=1):
    mask = _prepare_modality_mask(modality_mask, latents)
    if mask is None:
        return torch.max(latents, dim=dim)[0]
    min_val = torch.finfo(latents.dtype).min
    masked = latents.masked_fill(_expand_mask(mask, latents) == 0, min_val)
    return masked.max(dim=dim)[0]


def masked_softmax(scores, modality_mask, dim):
    mask = _prepare_modality_mask(modality_mask, scores)
    if mask is None:
        return torch.softmax(scores, dim=dim)
    min_val = torch.finfo(scores.dtype).min
    while mask.ndim < scores.ndim:
        mask = mask.unsqueeze(-1)
    scores = scores.masked_fill(mask == 0, min_val)
    return torch.softmax(scores, dim=dim)


def gaussian_product_of_experts(
    means: torch.Tensor,
    logvars: torch.Tensor,
    modality_mask=None,
    prior_logvar: float = 0.0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gaussian Product of Experts over modality posteriors and a standard prior.

    Combines expert precisions and means:
        precision = prior_precision + sum_i precision_i
        variance  = 1 / precision
        mean      = variance * sum_i (mean_i * precision_i)

    Absent modalities (modality_mask == 0) do not contribute. The prior defaults
    to N(0, I), i.e. prior_logvar = 0.

    Args:
        means:   [B, n_omics, latent_dim] encoder means
        logvars: [B, n_omics, latent_dim] encoder log-variances
    Returns:
        fused_mean [B, latent_dim], fused_logvar [B, latent_dim]
    """
    prior_precision = torch.exp(torch.tensor(-prior_logvar, device=means.device, dtype=means.dtype))
    expert_precision = torch.exp(-logvars)

    mask = _prepare_modality_mask(modality_mask, means)
    if mask is not None:
        expert_precision = expert_precision * _expand_mask(mask, means)

    precision = prior_precision + expert_precision.sum(dim=1)
    variance = 1.0 / precision.clamp_min(eps)

    weighted_mean = (means * expert_precision).sum(dim=1)
    fused_mean = variance * weighted_mean
    fused_logvar = torch.log(variance.clamp_min(eps))
    return fused_mean, fused_logvar


def zero_fused_when_all_absent(fused, modality_mask):
    if modality_mask is None:
        return fused
    mask = modality_mask.to(device=fused.device)
    if mask.dtype == torch.bool:
        mask = mask.float()
    else:
        mask = mask.float()
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand(fused.shape[0], -1)
    all_absent = mask.sum(dim=1) == 0
    return torch.where(
        all_absent.unsqueeze(-1),
        torch.zeros_like(fused),
        fused,
    )


class AttentionCachingFusionMixin:
    """Mixin that stores the latest attention-like tensor for downstream visualization."""

    def _cache_attention(self, attention_map):
        self.last_attention_map = attention_map.detach()

    def get_last_attention_map(self):
        return getattr(self, 'last_attention_map', None)


class AdditiveFusion(nn.Module):
    """
    Performs element-wise addition across the latent representations of each omic input.
    """

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, latents: torch.Tensor, modality_mask=None) -> torch.Tensor:
        fused = masked_sum_latents(latents, modality_mask, dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class MultiplicativeFusion(nn.Module):
    """
    Performs element-wise multiplication across the latent representations of each omic input.
    """

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, latents: torch.Tensor, modality_mask=None) -> torch.Tensor:
        fused = masked_prod_latents(latents, modality_mask, dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class AffineProductRMSFusion(nn.Module):
    """``affine_product_rms``: product of ``1 + z_m`` over present modalities,
    L2-normalised and scaled by ``sqrt(D)`` (unit RMS per element)."""

    def __init__(self, **kwargs):
        super().__init__()
        self.eps = kwargs.get("eps", 1e-8)

    def forward(self, latents, modality_mask=None):
        mask = _prepare_modality_mask(modality_mask, latents)
        factors = latents + 1.0
        if mask is not None:
            present = _expand_mask(mask, latents) > 0
            factors = torch.where(present, factors, torch.ones_like(latents))
        prod = torch.prod(factors, dim=1)
        fused = prod / (torch.norm(prod, dim=1, keepdim=True) + self.eps)
        fused = zero_fused_when_all_absent(fused, modality_mask)
        return fused * (float(latents.shape[-1]) ** 0.5)


class GaussianProductOfExpertsFusion(nn.Module):
    """
    Distribution-level Gaussian Product of Experts for variational encoders.

    Fuses per-modality (mean, logvar) posteriors with a N(0, I) prior using
    precision-weighted combination. Requires encoder means and log-variances;
    sampled latents are only used when reparameterizing the fused posterior.
    Input:  means    - [B, n_omics, latent_dim]
            logvars  - [B, n_omics, latent_dim]
    Output: fused    - [B, latent_dim]
    """
    distribution_fusion = True

    def __init__(self, **kwargs):
        super().__init__()
        self.prior_logvar = kwargs.get('prior_logvar', 0.0)
        self.eps = kwargs.get('eps', 1e-8)

    def forward(self, latents, modality_mask=None, means=None, logvars=None, **kwargs):
        del latents, kwargs
        if means is None or logvars is None:
            raise ValueError(
                "GaussianProductOfExpertsFusion requires encoder means and logvars"
            )
        fused_mean, fused_logvar = gaussian_product_of_experts(
            means,
            logvars,
            modality_mask=modality_mask,
            prior_logvar=self.prior_logvar,
            eps=self.eps,
        )
        if self.training:
            std = torch.exp(0.5 * fused_logvar)
            noise = torch.randn_like(std)
            fused = fused_mean + noise * std
        else:
            fused = fused_mean
        return zero_fused_when_all_absent(fused, modality_mask)


class MaximumFusion(nn.Module):
    """
    Performs maximum value filtering between the latent representations of each omic input.
    """

    def __init__(self, **kwargs):
        super(MaximumFusion, self).__init__()

    def forward(self, latents, modality_mask=None):
        fused = masked_max_latents(latents, modality_mask, dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class ConcatenationFusion(nn.Module):
    """
    Performs concatenation of the latent representations of each omic input
    and projects it to a fixed latent dimension.
    """

    def __init__(self, **kwargs):
        super(ConcatenationFusion, self).__init__()
        latent_dim = kwargs.get('latent_dim')
        latents_n = kwargs.get('latents_n')
        init_seed = kwargs.get('init_seed')

        with seeded_init(_offset_seed(init_seed, INIT_SEED_OFFSET_P)):
            self.projector = nn.Linear(latents_n*latent_dim, latent_dim)

    def forward(self, latents, modality_mask=None):
        # latents: [B, n_omics, latent_dim]
        mask = _prepare_modality_mask(modality_mask, latents)
        if mask is not None:
            latents = latents * _expand_mask(mask, latents)
        latents_list = torch.unbind(latents, dim=1)
        z = torch.cat(latents_list, dim=1)
        fused = self.projector(z)
        return zero_fused_when_all_absent(fused, modality_mask)


class AverageFusion(nn.Module):
    """
    Performs averaging between the latent representations of each omic input.
    """

    def __init__(self, **kwargs):
        super(AverageFusion, self).__init__()

    def forward(self, latents, modality_mask=None):
        fused = masked_mean_latents(latents, modality_mask, dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class JointNonlinearBlock(nn.Module):
    """``G(u) = W2 Dropout(GELU(W1 u + b1)) + b2``, shared by ``concat_mlp`` and the MLP head."""

    def __init__(self, dim: int, dropout: float = JOINT_BLOCK_DROPOUT, init_seed=None):
        super().__init__()
        with seeded_init(init_seed):
            self.net = nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(dim, dim),
            )

    def forward(self, x):
        return self.net(x)


class ConcatMLPFusion(nn.Module):
    """``concat_mlp``: ``z = G(P(vec H))``, the ``concat`` projection followed by a
    :class:`JointNonlinearBlock`."""

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        latents_n = kwargs.get('latents_n')
        init_seed = kwargs.get('init_seed')
        with seeded_init(_offset_seed(init_seed, INIT_SEED_OFFSET_P)):
            self.projector = nn.Linear(latents_n * latent_dim, latent_dim)
        self.joint = JointNonlinearBlock(
            latent_dim,
            dropout=kwargs.get('joint_dropout', JOINT_BLOCK_DROPOUT),
            init_seed=_offset_seed(init_seed, INIT_SEED_OFFSET_G),
        )

    def forward(self, latents, modality_mask=None):
        mask = _prepare_modality_mask(modality_mask, latents)
        if mask is not None:
            latents = latents * _expand_mask(mask, latents)
        projected = self.projector(torch.cat(torch.unbind(latents, dim=1), dim=1))
        fused = self.joint(projected)
        return zero_fused_when_all_absent(fused, modality_mask)


class LowRankBilinearFusion(nn.Module):
    """Pairwise low-rank bilinear fusion (``lowrank_bilinear``; not LMF).

    ``z = W_o [ Σ_m U_m h_m ; mean_{i<j present} (V_i h_i) ⊙ (V_j h_j) ] + b``
    with rank ``r`` projections ``U_m, V_m ∈ R^{r×D}``. A pair enters the mean
    only when both modalities are present; with fewer than two present
    modalities the interaction half is zero. All-absent rows give zero.
    """

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = int(kwargs.get('latent_dim'))
        latents_n = int(kwargs.get('latents_n'))
        rank = int(kwargs.get('rank', 16))
        self.rank = rank
        self.additive = nn.ModuleList(
            [nn.Linear(latent_dim, rank, bias=False) for _ in range(latents_n)]
        )
        self.factors = nn.ModuleList(
            [nn.Linear(latent_dim, rank, bias=False) for _ in range(latents_n)]
        )
        self.out = nn.Linear(2 * rank, latent_dim)
        if latents_n >= 2:
            pairs = torch.combinations(torch.arange(latents_n), r=2)
        else:
            pairs = torch.zeros((0, 2), dtype=torch.long)
        self.register_buffer("pairs", pairs, persistent=False)

    def forward(self, latents, modality_mask=None):
        B, M, _ = latents.shape
        mask = _prepare_modality_mask(modality_mask, latents)
        if mask is None:
            mask = latents.new_ones(B, M)
        mask = mask.to(dtype=latents.dtype)
        add_terms = torch.stack(
            [proj(latents[:, m]) for m, proj in enumerate(self.additive)], dim=1
        )  # [B, M, r]
        additive = (add_terms * mask.unsqueeze(-1)).sum(dim=1)
        if self.pairs.shape[0] > 0:
            factors = torch.stack(
                [proj(latents[:, m]) for m, proj in enumerate(self.factors)], dim=1
            )  # [B, M, r]
            i, j = self.pairs[:, 0], self.pairs[:, 1]
            prods = factors[:, i] * factors[:, j]  # [B, P, r]
            pair_mask = (mask[:, i] * mask[:, j]).unsqueeze(-1)  # [B, P, 1]
            n_pairs = pair_mask.sum(dim=1).clamp_min(1.0)
            interaction = (prods * pair_mask).sum(dim=1) / n_pairs
        else:
            interaction = additive.new_zeros(B, self.rank)
        fused = self.out(torch.cat([additive, interaction], dim=-1))
        return zero_fused_when_all_absent(fused, modality_mask)


class ModalityTypeEmbedding(nn.Module):
    """Learned per-modality vector ``e_m`` added to ``h_m`` (absent slots stay zero)."""

    def __init__(self, latents_n: int, latent_dim: int, std: float = 0.02):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(int(latents_n), int(latent_dim)) * std)

    def forward(self, latents, modality_mask=None):
        out = latents + self.embedding.unsqueeze(0).to(dtype=latents.dtype)
        mask = _prepare_modality_mask(modality_mask, latents)
        if mask is not None:
            out = _mask_sequence_latents_where(out, mask)
        return out


class SoftAttentionPoolingFusion(AttentionCachingFusionMixin, nn.Module):
    """
    Learns soft attention weights over omic latent vectors and combines them via weighted sum.

    The attention score can be computed with one of four scorer types:
    - shared linear scorer
    - shared MLP scorer
    - modality-specific linear scorers
    - modality-specific MLP scorers

    Use `scoring_mode` in {"shared_linear", "shared_mlp", "modality_linear", "modality_mlp"}.
    `deep_scoring=True` is shorthand for "shared_mlp".
    Input:  latents  - [B, n_omics, latent_dim]
    Output: fused    - [B, latent_dim]
    """

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        num_omics = kwargs.get('latents_n')
        deep_scoring = kwargs.get('deep_scoring', False)
        scoring_mode = kwargs.get('scoring_mode')
        if scoring_mode is None:
            scoring_mode = 'shared_mlp' if deep_scoring else 'shared_linear'
        self.scoring_mode = scoring_mode

        if self.scoring_mode == 'shared_mlp':
            self.score = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.ReLU(),
                nn.Linear(latent_dim, 1)
            )
        elif self.scoring_mode == 'shared_linear':
            self.score = nn.Linear(latent_dim, 1)
        elif self.scoring_mode == 'modality_linear':
            if num_omics is None:
                raise ValueError("'latents_n' is required when scoring_mode='modality_linear'")
            self.omic_weights = nn.ModuleList([
                nn.Linear(latent_dim, 1) for _ in range(num_omics)
            ])
        elif self.scoring_mode == 'modality_mlp':
            if num_omics is None:
                raise ValueError("'latents_n' is required when scoring_mode='modality_mlp'")
            self.omic_weights = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(latent_dim, latent_dim),
                    nn.ReLU(),
                    nn.Linear(latent_dim, 1)
                )
                for _ in range(num_omics)
            ])
        else:
            raise ValueError(f"Unknown scoring_mode: {self.scoring_mode}")

    def forward(self, latents, modality_mask=None):
        if self.scoring_mode in {'modality_linear', 'modality_mlp'}:
            scores = [layer(latents[:, i]) for i, layer in enumerate(self.omic_weights)]
            scores = torch.cat(scores, dim=1).unsqueeze(-1)
        else:
            scores = self.score(latents)
        weights = masked_softmax(scores, modality_mask, dim=1)
        self._cache_attention(weights)
        fused = torch.sum(weights * latents, dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class MixtureOfExpertsFusion(AttentionCachingFusionMixin, nn.Module):
    """
    Mixture of Experts with top-k routing for multi-omic fusion.

    One expert MLP per modality; a shared gate routes each omic latent to the
    top-k experts. With the small expert counts typical of multi-omics (a few
    modalities), all experts are evaluated in batched matmuls and routing is
    applied via gather — no per-sample Python dispatch.

    Input:  latents  - [B, n_omics, latent_dim]
    Output: fused    - [B, latent_dim]
    """

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        num_omics = kwargs.get('latents_n')
        top_k = kwargs.get('top_k', num_omics)

        self.top_k = min(top_k, num_omics)
        self.num_omics = num_omics
        self.latent_dim = latent_dim

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.ReLU(),
                nn.Linear(latent_dim, latent_dim),
            )
            for _ in range(num_omics)
        ])

        self.gating = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_omics),
        )

    def forward(self, latents, modality_mask=None):
        """
        latents: [B, n_omics, latent_dim]
        Returns: [B, latent_dim] fused representation
        """
        B, n_omics, latent_dim = latents.shape
        mask = _prepare_modality_mask(modality_mask, latents)

        gating_logits = self.gating(latents)
        if mask is not None:
            gating_logits = gating_logits.masked_fill(
                mask.unsqueeze(-1) == 0,
                torch.finfo(gating_logits.dtype).min,
            )
        gating_probs = torch.softmax(gating_logits, dim=-1)
        self._cache_attention(gating_probs)

        gate_values, gate_indices = torch.topk(gating_logits, k=self.top_k, dim=-1)
        gate_weights = torch.softmax(gate_values, dim=-1)

        # Evaluate every expert on every (batch, omic) token in one pass each.
        flat = latents.reshape(B * n_omics, latent_dim)
        expert_stack = torch.stack(
            [expert(flat) for expert in self.experts], dim=1
        )  # [B*M, E, D]
        expert_stack = expert_stack.reshape(B, n_omics, n_omics, latent_dim)

        gather_idx = gate_indices.unsqueeze(-1).expand(-1, -1, -1, latent_dim)
        selected = torch.gather(expert_stack, 2, gather_idx)  # [B, M, top_k, D]
        stacked = (selected * gate_weights.unsqueeze(-1)).sum(dim=2)  # [B, M, D]

        fused = masked_mean_latents(stacked, modality_mask, dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class SelfAttentionFusion(AttentionCachingFusionMixin, nn.Module):
    """
    INTER-OMIC Scaled Dot-product Self-Attention
    Applies self-attention across omic latent representations to model inter-omic dependencies.

    Each omic representation is treated as a token in a sequence. A multi-head self-attention
    mechanism learns how each omic interacts with the others, and the final fused representation
    is obtained by averaging the attended outputs.
    """

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        num_heads = kwargs.get('num_heads', 1)
        pooling = kwargs.get('pooling', 'mean')
        dropout = kwargs.get('dropout', kwargs.get('attn_dropout', 0.0))
        if pooling not in {'mean', 'weighted'}:
            raise ValueError("'pooling' must be either 'mean' or 'weighted'")
        self.pooling = pooling
        self.num_heads = num_heads
        self.type_embedding = (
            ModalityTypeEmbedding(kwargs.get('latents_n'), latent_dim)
            if kwargs.get('modality_type_embedding', False)
            else None
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        if self.pooling == 'weighted':
            self.attn_pool = nn.Sequential(
                nn.Linear(latent_dim, 1),
                nn.Softmax(dim=1)
            )

    def forward(self, latents, modality_mask=None):
        if self.type_embedding is not None:
            latents = self.type_embedding(latents, modality_mask)
        safe_latents, key_padding_mask, orig_mask = _prepare_attention_inputs(
            latents, modality_mask
        )
        attn_output, attn_weights = self.attention(
            safe_latents,
            safe_latents,
            safe_latents,
            need_weights=True,
            average_attn_weights=False,
            key_padding_mask=key_padding_mask,
        )
        self._cache_attention(attn_weights)
        attn_output = _mask_sequence_latents_where(attn_output, orig_mask)
        if self.pooling == 'mean':
            fused = masked_mean_latents(attn_output, orig_mask, dim=1)
        else:
            weights = self.attn_pool(attn_output)
            if orig_mask is not None:
                weights = weights * _expand_mask(orig_mask, attn_output)
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            fused = (attn_output * weights).sum(dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class LearnedQueryAttentionFusion(AttentionCachingFusionMixin, nn.Module):
    """
    Scaled Dot-Product Attention fusion with a learned query token.

    A single learned query attends over omic latent tokens (keys/values),
    producing one fused representation per sample.
    Input:  latents  - [B, n_omics, latent_dim]
    Output: fused    - [B, latent_dim]
    """

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        attn_dropout = kwargs.get('attn_dropout', kwargs.get('dropout', 0.0))

        self.attn_dropout_p = float(attn_dropout)
        self.attn_drop = nn.Dropout(self.attn_dropout_p)
        self.query = nn.Parameter(torch.empty(1, 1, latent_dim))
        self.key_proj = nn.Linear(latent_dim, latent_dim)
        self.value_proj = nn.Linear(latent_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.query)

    def forward(self, latents: torch.Tensor, modality_mask=None) -> torch.Tensor:
        B, _, _ = latents.shape
        safe_latents, _, orig_mask = _prepare_attention_inputs(latents, modality_mask)
        score_mask = _attention_score_mask(modality_mask, latents)

        q = self.query.expand(B, -1, -1)
        k = self.key_proj(safe_latents)
        v = self.value_proj(safe_latents)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (k.shape[-1] ** 0.5)
        if score_mask is not None:
            scores = scores.masked_fill(
                score_mask.unsqueeze(1) == 0,
                torch.finfo(scores.dtype).min,
            )
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)
        self._cache_attention(weights)

        attn_out = torch.matmul(weights, v)
        fused = self.out_proj(attn_out.squeeze(1))
        return zero_fused_when_all_absent(fused, orig_mask)


class TransformerFusion(nn.Module):
    """
    Uses a Transformer encoder to model higher-order interactions across omics.

    The transformer allows the model to learn more complex relationships between omic views
    using multiple stacked attention layers and feed-forward sublayers.
    """

    def __init__(self, **kwargs):
        super().__init__()
        # Required parameter (must be provided or KeyError will be raised)
        latent_dim = kwargs.get('latent_dim')
        # Optional parameters with defaults
        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 2)
        dropout = kwargs.get('dropout', 0.1)
        pooling = kwargs.get('pooling', 'mean')
        if pooling not in {'mean', 'weighted'}:
            raise ValueError("'pooling' must be either 'mean' or 'weighted'")
        self.pooling = pooling

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                 num_layers=num_layers,
                                                 enable_nested_tensor=False)
        if self.pooling == 'weighted':
            self.attn_pool = nn.Sequential(
                nn.Linear(latent_dim, 1),
                nn.Softmax(dim=1)
            )

    def forward(self, latents, modality_mask=None):
        safe_latents, key_padding_mask, orig_mask = _prepare_attention_inputs(
            latents, modality_mask
        )
        x = self.transformer(safe_latents, src_key_padding_mask=key_padding_mask)
        x = _mask_sequence_latents_where(x, orig_mask)
        if self.pooling == 'mean':
            fused = masked_mean_latents(x, orig_mask, dim=1)
        else:
            weights = self.attn_pool(x)
            if orig_mask is not None:
                weights = weights * _expand_mask(orig_mask, x)
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            fused = (x * weights).sum(dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)


class TransformerFusionBottleneck(nn.Module):
    """
    Uses a Transformer encoder to model higher-order interactions across omics.

    The transformer allows the model to learn more complex relationships between omic views
    using multiple stacked attention layers and feed-forward sublayers.
    """

    def __init__(self, **kwargs):
        super().__init__()
        # Required parameter (must be provided or KeyError will be raised)
        latents_n = kwargs.get('latents_n')
        latent_dim = kwargs.get('latent_dim')
        # Optional parameters with defaults
        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 2)
        dropout = kwargs.get('dropout', 0.1)
        activation = kwargs.get('activation', nn.PReLU)()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                 num_layers=num_layers,
                                                 enable_nested_tensor=False)

        self.bottleneck = nn.Linear(latents_n*latent_dim, latent_dim)

    def forward(self, latents, modality_mask=None):
        safe_latents, key_padding_mask, orig_mask = _prepare_attention_inputs(
            latents, modality_mask
        )
        x = self.transformer(safe_latents, src_key_padding_mask=key_padding_mask)
        x = _mask_sequence_latents_where(x, orig_mask)
        fused = self.bottleneck(x.reshape(x.size(dim=0), -1))
        return zero_fused_when_all_absent(fused, modality_mask)


class CustomTransformerFusionBottleneck(AttentionCachingFusionMixin, nn.Module):
    """
    Transformer-based fusion bottleneck for omics latent representations.
    Returns fused vector and attention maps.
    """

    def __init__(self, **kwargs):
        super().__init__()
        # Required parameter (must be provided or KeyError will be raised)
        latents_n = kwargs.get('latents_n')
        latent_dim = kwargs.get('latent_dim')
        # Optional parameters with defaults
        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 1)
        dropout = kwargs.get('dropout', 0.1)
        activation = kwargs.get('activation', 'gelu')
        if not isinstance(activation, str):
            # Module callables are mapped to gelu.
            activation = 'gelu'
        norm_first = kwargs.get('norm_first', True)
        self.num_heads = num_heads
        self.norm_first = bool(norm_first)
        self.activation_name = activation

        encoder_layer = CustomTransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=self.norm_first,
        )
        self.transformer = CustomTransformerEncoder(encoder_layer, num_layers)
        self.bottleneck = nn.Linear(latents_n * latent_dim, latent_dim)

    def forward(self, latents: torch.Tensor, modality_mask=None) -> torch.Tensor:
        safe_latents, key_padding_mask, orig_mask = _prepare_attention_inputs(
            latents, modality_mask
        )
        x, attn_weights = self.transformer(
            safe_latents, src_key_padding_mask=key_padding_mask
        )
        x = _mask_sequence_latents_where(x, orig_mask)
        fused = self.bottleneck(x.reshape(x.size(0), -1))
        if attn_weights:
            stacked = torch.stack(attn_weights, dim=0)
            self._cache_attention(stacked)
        return zero_fused_when_all_absent(fused, modality_mask)


class TransformerFusionSharedCLS(nn.Module):
    """
    Fuses multiple latent vectors using a TransformerEncoder but prepend a CLS token first.
    Creates a trainable CLS token.
    - Attaches CLS vector as an extra ("summarizing") omic, at the beginning of the latent sequence.
    - Runs it all through a transformer encoder.
    - Returns only the updated CLS token as the final fused embedding.
    """

    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 1)
        dropout = kwargs.get('dropout', 0.1)
        activation = kwargs.get('activation', 'gelu')
        if not isinstance(activation, str):
            activation = 'gelu'
        norm_first = kwargs.get('norm_first', True)
        self.num_heads = num_heads

        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_dim))
        self.type_embedding = (
            ModalityTypeEmbedding(kwargs.get('latents_n'), latent_dim)
            if kwargs.get('modality_type_embedding', False)
            else None
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=bool(norm_first),
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                 enable_nested_tensor=False)

    def forward(self, latents, modality_mask=None):
        if self.type_embedding is not None:
            latents = self.type_embedding(latents, modality_mask)
        batch_size = latents.size(0)
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, latents], dim=1)
        if modality_mask is not None:
            cls_present = torch.ones(
                batch_size, 1, device=latents.device, dtype=modality_mask.dtype
            )
            padding_mask = torch.cat([cls_present, modality_mask], dim=1) == 0
        else:
            padding_mask = None
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        return x[:, 0]


class TransformerFusionIndividualCLS(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.latent_dim = kwargs.get('latent_dim')
        self.modalities = kwargs.get('modalities')  # e.g. ["rna", "meth", "prot"]
        self.num_layers = kwargs.get('num_layers', 1)
        self.num_heads = kwargs.get('num_heads', 2)
        self.dropout = kwargs.get('dropout', 0.1)

        # One CLS token per modality
        self.cls_tokens = nn.ParameterDict({
            mod: nn.Parameter(torch.randn(1, 1, self.latent_dim))
            for mod in self.modalities
        })

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.latent_dim,
            nhead=self.num_heads,
            dim_feedforward=4 * self.latent_dim,
            dropout=self.dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, self.num_layers,
                                                 enable_nested_tensor=False)
        self.fuse_proj = nn.Linear(len(self.modalities) * self.latent_dim, self.latent_dim)

    def forward(self, latents, modality_mask=None):
        """
        latents: Tensor of shape (B, M, D)
        where M = number of modalities = len(self.modalities)
        """
        B, M, D = latents.shape
        assert M == len(self.modalities), (
            f"Expected {len(self.modalities)} modalities but got tensor with {M}"
        )
        mask = _prepare_modality_mask(modality_mask, latents)

        tokens = []
        for i, mod in enumerate(self.modalities):
            lat = latents[:, i:i+1, :]
            cls_mod = self.cls_tokens[mod].expand(B, 1, D)
            seq = torch.cat([cls_mod, lat], dim=1)
            tokens.append(seq)

        x = torch.cat(tokens, dim=1)
        if mask is not None:
            cls_present = torch.ones(B, 1, device=latents.device, dtype=mask.dtype)
            padding_mask = torch.cat(
                [torch.cat([cls_present, mask[:, i:i+1]], dim=1) for i in range(M)],
                dim=1,
            ) == 0
        else:
            padding_mask = None
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        cls_outputs = {}
        for i, mod in enumerate(self.modalities):
            cls_outputs[mod] = x[:, 2*i]

        z_cat = torch.cat([cls_outputs[mod] for mod in self.modalities], dim=-1)
        fused = self.fuse_proj(z_cat)
        return zero_fused_when_all_absent(fused, modality_mask)


class HierarchicalAttention(nn.Module):
    """
    Modality-level transformer fusion with a bottleneck projection.

    Cross-sample (batch-as-sequence) attention was intentionally removed: it
    makes predictions depend on mini-batch composition and is transductive at
    evaluation time, which is invalid for inductive patient-level inference.
    """

    def __init__(self, **kwargs):
        super().__init__()

        latents_n = kwargs.get('latents_n')
        latent_dim = kwargs.get('latent_dim')

        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 2)
        dropout = kwargs.get('dropout', 0.1)

        if kwargs.get('use_sample_attention', False):
            raise ValueError(
                "HierarchicalAttention does not support use_sample_attention: "
                "cross-sample attention depends on batch composition."
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.modality_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.bottleneck = nn.Linear(latents_n * latent_dim, latent_dim)

    def forward(self, latents, modality_mask=None):
        """
        latents: [B, K, D]
        """
        safe_latents, key_padding_mask, orig_mask = _prepare_attention_inputs(
            latents, modality_mask
        )
        x = self.modality_transformer(
            safe_latents, src_key_padding_mask=key_padding_mask
        )
        x = _mask_sequence_latents_where(x, orig_mask)
        fused = self.bottleneck(x.reshape(x.size(0), -1))
        return zero_fused_when_all_absent(fused, modality_mask)


# This applies attention across the D dimension for every (B, K) item.
class FeatureAttention(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        latent_dim = kwargs.get('latent_dim')
        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 2)
        dropout = kwargs.get('dropout', 0.1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                 enable_nested_tensor=False)

    def forward(self, x: torch.Tensor, modality_mask=None) -> torch.Tensor:
        B, K, D = x.size()
        x_in = x.reshape(B * K, D).unsqueeze(1)
        x_out = self.transformer(x_in)
        out = x_out.squeeze(1).reshape(B, K, D)
        if modality_mask is not None:
            out = _mask_sequence_latents_where(out, modality_mask)
        return out


class ModularHierarchicalAttention(nn.Module):
    """
    Modular multiomics fusion with configurable attention steps.

    Allowed steps: ``feature`` (D-wise) and ``modality`` (K-wise + bottleneck).
    Cross-sample attention is not supported (batch-composition-dependent).

    Input: [B, K, D] (Batch, Modalities, Latent Dimension)
    """

    _ALLOWED_STEPS = frozenset({'feature', 'modality'})

    def __init__(self, **kwargs):

        super().__init__()

        latents_n = kwargs.get('latents_n')
        latent_dim = kwargs.get('latent_dim')
        num_layers = kwargs.get('num_layers', 1)
        num_heads = kwargs.get('num_heads', 2)
        dropout = kwargs.get('dropout', 0.1)
        attention_sequence = kwargs.get('attention_sequence') or ("feature", "modality")

        if not attention_sequence:
            raise ValueError(
                "ModularHierarchicalAttention requires a non-empty "
                "attention_sequence of {'feature', 'modality'}."
            )

        self.attention_sequence = [s.lower() for s in attention_sequence]
        unknown = set(self.attention_sequence) - self._ALLOWED_STEPS
        if unknown:
            raise ValueError(
                f"Unsupported attention steps {sorted(unknown)}; "
                f"allowed: {sorted(self._ALLOWED_STEPS)}. "
                "Cross-sample ('sample') attention was removed because it makes "
                "predictions depend on mini-batch composition."
            )

        self.attention_modules = nn.ModuleDict()

        if 'feature' in self.attention_sequence:
            self.attention_modules['feature'] = FeatureAttention(
                latent_dim=latent_dim,
                num_heads=kwargs.get('feature_heads', num_heads),
                num_layers=kwargs.get('feature_layers', num_layers),
                dropout=dropout
            )

        if 'modality' in self.attention_sequence:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=kwargs.get('modality_heads', num_heads),
                dim_feedforward=4 * latent_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True
            )
            self.attention_modules['modality'] = nn.TransformerEncoder(
                encoder_layer,
                num_layers=kwargs.get('modality_layers', num_layers),
                enable_nested_tensor=False
            )
            self.bottleneck = nn.Linear(latents_n * latent_dim, latent_dim)

    def forward(self, latents: torch.Tensor, modality_mask=None) -> torch.Tensor:
        x = latents

        for step in self.attention_sequence:

            if step == 'feature':
                x = self.attention_modules['feature'](x, modality_mask=modality_mask)

            elif step == 'modality':
                safe_latents, key_padding_mask, orig_mask = _prepare_attention_inputs(
                    x, modality_mask
                )
                x = self.attention_modules['modality'](
                    safe_latents, src_key_padding_mask=key_padding_mask
                )
                x = _mask_sequence_latents_where(x, orig_mask)
                B, K, D = x.size()
                x = self.bottleneck(x.reshape(B, -1))

        if 'modality' not in self.attention_sequence and x.dim() == 3:
            x = masked_mean_latents(x, modality_mask, dim=1)

        return zero_fused_when_all_absent(x, modality_mask)


class LearnedWeightedFusion(AttentionCachingFusionMixin, nn.Module):
    """Global (non-sample-specific) learned modality weights + masked sum.

    Distinct from soft-attention pooling: weights are a single parameter vector
    shared across samples, not a function of the latent tokens.
    """

    def __init__(self, **kwargs):
        super().__init__()
        latents_n = int(kwargs.get("latents_n"))
        self.logits = nn.Parameter(torch.zeros(latents_n))

    def forward(self, latents, modality_mask=None):
        # latents: [B, M, D]
        scores = self.logits.view(1, -1).expand(latents.size(0), -1)
        weights = masked_softmax(scores, modality_mask, dim=1)
        self._cache_attention(weights.unsqueeze(-1))
        fused = (latents * weights.unsqueeze(-1)).sum(dim=1)
        return zero_fused_when_all_absent(fused, modality_mask)
