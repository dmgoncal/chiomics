"""Factorized glycosylation decoder on an XVAE context encoder.

The XVAE encodes a patient's routine omics. The decoder scores any (site,
glycan) pair for that patient from the latent, a site embedding computed from
peptide features and a glycan embedding computed from monosaccharide counts.
Sites and glycans are embedded from features rather than identities, so unseen
ones can be scored.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.autograd import Function

from chiomics.common.constants import FUSION_MAP
from chiomics.learning import fusions
from chiomics.learning.models import XVAE


# ============================================================================
# Feature-derived encoders (no identity lookup tables -- see tests/test_glyco.py
# for a guard that enforces this)
# ============================================================================

def _mlp(dims: List[int], activation: Callable = nn.GELU, dropout: float = 0.0) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class GlycanEncoder(nn.Module):
    """Embeds a glycan composition feature vector (see
    ``data.glycan_feature_vector``). Purely a function of the
    composition, so it embeds glycan structures never seen in training."""

    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: Optional[int] = None,
                 dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or max(embed_dim, input_dim)
        self.net = _mlp([input_dim, hidden_dim, embed_dim], dropout=dropout)

    def forward(self, glycan_features: torch.Tensor) -> torch.Tensor:
        return self.net(glycan_features)


class GlycositeEncoder(nn.Module):
    """Embeds a glycosite's peptide feature vector (see
    ``data.peptide_feature_vector``). Purely a function of
    the peptide sequence, so it embeds sites never seen in training."""

    def __init__(self, input_dim: int, embed_dim: int, hidden_dim: Optional[int] = None,
                 dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or max(embed_dim, input_dim // 2)
        self.net = _mlp([input_dim, hidden_dim, embed_dim], dropout=dropout)

    def forward(self, site_features: torch.Tensor) -> torch.Tensor:
        return self.net(site_features)


# ============================================================================
# Factorized decoder: bilinear site x glycan interaction + FiLM modulation
# by the molecular-state latent
# ============================================================================

class FactorizedGlycoDecoder(nn.Module):
    """Predicts (detection probability, within-site-centered value) for a
    (sample, site, glycan) triple from:
      - z_s: fused molecular-state latent for the sample
      - e_site: feature-derived glycosite embedding
      - e_glycan: feature-derived glycan embedding
      - gene_abundance: sample-specific protein abundance for the site's
        gene (z-scored) + a missing-value flag (the model must beat a
        protein-abundance-only baseline; this input makes that comparison
        fair by giving the decoder the same signal a baseline would use)
      - site_glycan_mean (optional): train-fold population mean centered
        value for this (site, glycan); 0 for unseen pairs. Ablation that
        separates "relearn the per_site_glycan_mean baseline" from
        "add patient-specific signal".
      - cohort_onehot: absorbs CPTAC2 (OV) vs CPTAC3 (PDAC) platform effects;
        all-zero for cohorts never seen in training

    "Factorized" here means the decoder never indexes a lookup table keyed
    by glycopeptide identity: every input is a feature vector, so scoring
    generalizes to (site, glycan) combinations, sites, and cancers absent
    from training.
    """

    def __init__(
        self,
        z_dim: int,
        site_embed_dim: int,
        glycan_embed_dim: int,
        n_cohorts: int,
        bilinear_rank: int = 32,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        use_site_glycan_mean_prior: bool = False,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.site_embed_dim = site_embed_dim
        self.glycan_embed_dim = glycan_embed_dim
        self.n_cohorts = n_cohorts
        self.bilinear_rank = bilinear_rank
        self.use_site_glycan_mean_prior = use_site_glycan_mean_prior

        # gene_abundance + missing_flag (+ optional site_glycan_mean prior)
        side_channels = 3 if use_site_glycan_mean_prior else 2
        context_dim = site_embed_dim + glycan_embed_dim + side_channels
        self.film = nn.Linear(z_dim, 2 * context_dim)

        self.site_proj = nn.Linear(site_embed_dim, bilinear_rank)
        self.glycan_proj = nn.Linear(glycan_embed_dim, bilinear_rank)

        trunk_dim = context_dim + bilinear_rank + n_cohorts
        self.trunk = _mlp([trunk_dim, hidden_dim, hidden_dim], dropout=dropout)
        self.detection_head = nn.Linear(hidden_dim, 1)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        z_s: torch.Tensor,
        e_site: torch.Tensor,
        e_glycan: torch.Tensor,
        gene_abundance: torch.Tensor,
        gene_missing_flag: torch.Tensor,
        cohort_onehot: torch.Tensor,
        site_glycan_mean: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if gene_abundance.dim() == 1:
            gene_abundance = gene_abundance.unsqueeze(-1)
        if gene_missing_flag.dim() == 1:
            gene_missing_flag = gene_missing_flag.unsqueeze(-1)

        parts = [e_site, e_glycan, gene_abundance, gene_missing_flag]
        if self.use_site_glycan_mean_prior:
            if site_glycan_mean is None:
                site_glycan_mean = torch.zeros(
                    e_site.shape[0], device=e_site.device, dtype=e_site.dtype
                )
            if site_glycan_mean.dim() == 1:
                site_glycan_mean = site_glycan_mean.unsqueeze(-1)
            parts.append(site_glycan_mean)

        context = torch.cat(parts, dim=-1)
        gamma, beta = self.film(z_s).chunk(2, dim=-1)
        modulated = context * (1.0 + gamma) + beta

        bilinear = self.site_proj(e_site) * self.glycan_proj(e_glycan)

        trunk_in = torch.cat([modulated, bilinear, cohort_onehot], dim=-1)
        hidden = self.trunk(trunk_in)

        detection_logit = self.detection_head(hidden).squeeze(-1)
        value_pred = self.value_head(hidden).squeeze(-1)
        return detection_logit, value_pred


# ============================================================================
# Optional cohort-adversarial domain-invariance penalty (ablatable)
# ============================================================================

class _GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def gradient_reversal(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradientReversal.apply(x, lambd)


class CohortAdversary(nn.Module):
    """Predicts cohort from z_s through a gradient-reversal layer.

    Training this classifier (whose gradient is reversed into z_s) pushes
    the molecular-state encoder toward cohort-invariant representations,
    so that transfer cannot rest on per-cohort shortcuts.
    """

    def __init__(self, z_dim: int, n_cohorts: int, hidden_dim: int = 64):
        super().__init__()
        self.net = _mlp([z_dim, hidden_dim, n_cohorts])

    def forward(self, z_s: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return self.net(gradient_reversal(z_s, lambd))


# ============================================================================
# Full model: XVAE context encoder + glyco decoder
# ============================================================================

class GlycoXVAE(nn.Module):
    """The framework's ``XVAE`` as context encoder with the factorized glyco
    decoder above. Missing context modalities are handled through
    ``modality_presence``, as in the rest of the framework.
    """

    def __init__(
        self,
        context_input_dims: List[int],
        z_dim: int,
        site_feature_dim: int,
        glycan_feature_dim: int,
        n_cohorts: int,
        site_embed_dim: int = 64,
        glycan_embed_dim: int = 32,
        bilinear_rank: int = 32,
        decoder_hidden_dim: int = 128,
        context_variational: bool = False,
        context_reduction: float = 0.7,
        context_dropout: float = 0.2,
        context_layer_dropout: float = 0.3,
        fuser: Optional[nn.Module] = None,
        fusion_type: str = "custom_transformer_bottleneck",
        decoder_dropout: float = 0.2,
        reconstruct_context: bool = True,
        context_constant_bottleneck: int = 512,
        latent_dropout: float = 0.0,
        use_site_glycan_mean_prior: bool = False,
    ):
        super().__init__()
        self.context_variational = context_variational
        self.reconstruct_context = reconstruct_context
        self.fusion_type = fusion_type
        self.use_site_glycan_mean_prior = use_site_glycan_mean_prior

        # NOTE: XVAE.encode() calls self.fuser(...) directly, so this must be
        # an instantiated fusion module (e.g. fusions.AdditiveFusion()), not
        # the class itself -- mirrors how chiomics.learning.utils.create_fold_model
        # builds `FUSION_MAP[args.fusion_type](**kwargs)` before passing it in.
        if fuser is None:
            if fusion_type not in FUSION_MAP:
                raise ValueError(
                    f"Unknown fusion_type={fusion_type!r}. "
                    f"Available: {sorted(FUSION_MAP)}"
                )
            fuser = FUSION_MAP[fusion_type](
                latents_n=len(context_input_dims),
                latent_dim=z_dim,
                dropout=context_dropout,
            )

        # CPTAC omics (unlike the heavily pre-filtered TCGA `local` mode
        # inputs elsewhere in the framework) can have 10k+ features per
        # modality. The geometric encoder/decoder cascade in
        # chiomics.learning.layers.Encoder/Decoder allocates its *first*
        # hidden layer at ~reduction * input_dim, which balloons to hundreds
        # of millions of parameters (and Adam states) for wide omics unless
        # a bottleneck collapses the input dimension first.
        context_constant_bottleneck = min(
            context_constant_bottleneck, min(context_input_dims)
        ) if context_input_dims else context_constant_bottleneck

        self.context_encoder = XVAE(
            input_dims_list=context_input_dims,
            latent_dim=z_dim,
            reduction=context_reduction,
            variational=context_variational,
            fuser=fuser,
            dropout_prob=context_dropout,
            layer_dropout=context_layer_dropout,
            latent_dropout=latent_dropout,
            constant_bottleneck=context_constant_bottleneck,
        )

        self.glycan_encoder = GlycanEncoder(glycan_feature_dim, glycan_embed_dim)
        self.site_encoder = GlycositeEncoder(site_feature_dim, site_embed_dim)
        self.decoder = FactorizedGlycoDecoder(
            z_dim=z_dim,
            site_embed_dim=site_embed_dim,
            glycan_embed_dim=glycan_embed_dim,
            n_cohorts=n_cohorts,
            bilinear_rank=bilinear_rank,
            hidden_dim=decoder_hidden_dim,
            dropout=decoder_dropout,
            use_site_glycan_mean_prior=use_site_glycan_mean_prior,
        )

    def encode_context(
        self, context_x: List[torch.Tensor], modality_presence: Optional[torch.Tensor] = None
    ):
        """Returns z_s (and means/logvars if variational)."""
        return self.context_encoder.encode(context_x, modality_presence=modality_presence)

    def forward(
        self,
        context_x: List[torch.Tensor],
        site_features: torch.Tensor,
        glycan_features: torch.Tensor,
        gene_abundance: torch.Tensor,
        gene_missing_flag: torch.Tensor,
        cohort_onehot: torch.Tensor,
        sample_of_row: torch.Tensor,
        modality_presence: Optional[torch.Tensor] = None,
        site_glycan_mean: Optional[torch.Tensor] = None,
    ):
        """
        Batches are organised as: a small batch of ``n_samples`` patients
        (``context_x``) and ``n_rows >= n_samples`` (sample, site, glycan)
        triples referencing them via ``sample_of_row`` (long tensor, values
        in [0, n_samples)). z_s is computed once per patient and gathered
        per row, which is what makes scoring many triples per patient cheap.
        """
        if self.context_variational:
            z_s_per_sample, means, logvars = self.encode_context(context_x, modality_presence)
        else:
            z_s_per_sample = self.encode_context(context_x, modality_presence)
            means, logvars = None, None

        z_s = z_s_per_sample.index_select(0, sample_of_row)

        e_site = self.site_encoder(site_features)
        e_glycan = self.glycan_encoder(glycan_features)

        detection_logit, value_pred = self.decoder(
            z_s, e_site, e_glycan, gene_abundance, gene_missing_flag, cohort_onehot,
            site_glycan_mean=site_glycan_mean,
        )

        context_recon = None
        if self.reconstruct_context:
            context_recon = self.context_encoder.decode(z_s_per_sample)

        return {
            "detection_logit": detection_logit,
            "value_pred": value_pred,
            "z_s_per_sample": z_s_per_sample,
            "means": means,
            "logvars": logvars,
            "context_recon": context_recon,
        }


class MonolithicGlycoXVAE(nn.Module):
    """Glycosylation as a plain reconstructed block inside the ``XVAE``,
    instead of the factorized decoder. It can only reconstruct glycopeptides
    seen in training.
    """

    def __init__(
        self,
        context_input_dims: List[int],
        glyco_dim: int,
        z_dim: int,
        context_variational: bool = False,
        context_reduction: float = 0.7,
        context_dropout: float = 0.2,
        context_layer_dropout: float = 0.3,
        fuser: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.context_variational = context_variational
        if fuser is None:
            fuser = fusions.AdditiveFusion()
        self.xvae = XVAE(
            input_dims_list=[*context_input_dims, glyco_dim],
            latent_dim=z_dim,
            reduction=context_reduction,
            variational=context_variational,
            fuser=fuser,
            dropout_prob=context_dropout,
            layer_dropout=context_layer_dropout,
        )

    def forward(self, x_list: List[torch.Tensor], modality_presence: Optional[torch.Tensor] = None):
        return self.xvae(x_list, modality_presence=modality_presence)
