import torch
import torch.nn as nn
from typing import Callable
import chiomics.learning.layers as layers
import chiomics.learning.fusions as fusions
from typing import Tuple, List, Union


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, reduction=0.7, variational=False,
                 dropout_prob=0.0, activation: Callable = nn.PReLU):
        super(Autoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.reduction = reduction
        self.variational = variational
        self.dropout_prob = dropout_prob
        self.activation = activation

        self.encoder = layers.Encoder(input_dim, latent_dim, reduction,
                                      variational, dropout_prob, activation)
        self.decoder = layers.Decoder(input_dim, latent_dim, reduction,
                                      variational, dropout_prob, activation)

    def encode(self, x):
        if self.variational:
            mean, logvar = self.encoder(x)
            if self.training:
                return self.reparameterize(mean, logvar), mean, logvar
            return mean, mean, logvar
        return self.encoder(x)

    def reparameterize(self, mean, logvar):
        # std = sqrt(var)​ = sqrt(exp(logvar)) = exp(logvar/2)
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mean + eps*std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        if self.variational:
            z, mean, logvar = self.encode(x)
            recon_x = self.decode(z)
            return recon_x, mean, logvar
        else:
            z = self.encode(x)
            recon_x = self.decode(z)
            return recon_x


class XVAE(nn.Module):
    """
    Cross-Omics Variational Autoencoder (XVAE) for multi-omics integration.

    This architecture:
    - Encodes each omic separately using its own encoder.
    - Optionally applies random omic dropout during training.
    - Fuses latent representations using a custom fuser.
    - Decodes the fused latent representation back into each omic space.

    Parameters:
        input_dims_list (List[int]): List of input dimensions for each omic.
        latent_dim (int): Dimension of the latent space per omic.
        reduction (float): Compression ratio in encoder/decoder layers.
        variational (bool): Whether to use variational layers.
        fuser (Callable): Fusion function for combining latent representations.
        dropout_prob (float): Dropout probability in encoder/decoder layers.
        activation (Callable): Activation function class.
        layer_dropout (bool): Randomly zero-mask one omic in training.
    """

    def __init__(self,
                 input_dims_list: List[int],
                 latent_dim: int,
                 reduction: float = 0.7,
                 variational: bool = False,
                 fuser: Callable = fusions.MultiplicativeFusion,
                 dropout_prob: float = 0.2,
                 activation: Callable = nn.PReLU,
                 layer_dropout: float = 0.5,
                 latent_dropout: float = 0.0,
                 constant_bottleneck: int = 0,
                 asymmetry_factor: int = 1,
                 apply_latent_modality_mask: bool = True):
        super().__init__()

        self.input_dims_list = input_dims_list
        self.enc_latent_dim = latent_dim
        self.dec_latent_dim = latent_dim
        self.reduction = reduction
        self.variational = variational
        self.fuser = fuser
        self.dropout_prob = dropout_prob
        self.activation = activation
        self.layer_dropout = layer_dropout
        self.latent_dropout = latent_dropout
        self.constant_bottleneck = constant_bottleneck
        self.asymmetry_factor = asymmetry_factor
        # When False, absent-modality latents are left unzeroed (E-CONFOUND ablation).
        self.apply_latent_modality_mask = bool(apply_latent_modality_mask)

        self.latent_dropout_layer = (
            nn.Dropout(p=self.latent_dropout) if self.latent_dropout > 0 else None
        )

        self.encoders = nn.ModuleList([
            layers.Encoder(input_dim, self.enc_latent_dim, self.reduction,
                           self.variational, self.dropout_prob,
                           self.activation, self.constant_bottleneck)
            for input_dim in self.input_dims_list
        ])

        self.reduction = self.reduction / self.asymmetry_factor

        self.decoders = nn.ModuleList([
            layers.Decoder(self.dec_latent_dim, input_dim, self.reduction,
                           self.variational, self.dropout_prob,
                           self.activation, self.constant_bottleneck)
            for input_dim in self.input_dims_list
        ])

    def _build_fusion_mask(
        self,
        modality_presence: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build per-sample modality presence mask for fusion."""
        n_modalities = len(self.encoders)
        if modality_presence is None:
            return torch.ones(batch_size, n_modalities, device=device)
        return modality_presence.to(device=device).float().clone()

    def _apply_layer_dropout(self, fusion_mask: torch.Tensor) -> torch.Tensor:
        """
        Per-sample modality dropout during training.

        Only drops among modalities present for that sample and only when at
        least two modalities are observed, so a valid sample never becomes
        all-absent.
        """
        if not self.training or self.layer_dropout <= 0:
            return fusion_mask

        mask = fusion_mask.clone()
        batch_size, _ = mask.shape
        drop_decision = torch.rand(batch_size, device=mask.device) < self.layer_dropout
        present_count = mask.sum(dim=1)
        eligible = drop_decision & (present_count >= 2)
        if not eligible.any():
            return mask

        eligible_idx = eligible.nonzero(as_tuple=True)[0]
        sub_probs = mask[eligible_idx]
        sub_probs = sub_probs / sub_probs.sum(dim=1, keepdim=True)
        dropped = torch.multinomial(sub_probs, num_samples=1).squeeze(1)
        mask[eligible_idx, dropped] = 0.0
        return mask

    def _mask_latent_list(self, tensors, fusion_mask):
        if fusion_mask is None or not getattr(self, "apply_latent_modality_mask", True):
            return tensors
        masked = []
        for i, tensor in enumerate(tensors):
            masked.append(
                layers.apply_modality_mask_to_latent(tensor, fusion_mask[:, i])
            )
        return masked

    def encode(
        self,
        x_list: List[torch.Tensor],
        modality_presence: torch.Tensor = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]]:
        """
        Encodes each input omic and fuses the latent representations.

        Args:
            x_list: Per-modality inputs (already zero-filled for missing values).
            modality_presence: Optional [B, n_modalities] tensor; 1 when the
                modality is observed for that sample. Per-sample layer dropout
                may additionally zero fusion weights for deliberately dropped
                modalities when at least two are present.

        Returns:
            If variational: (z_fused, means, logvars)
            Else: z_fused
        """
        batch_size = x_list[0].shape[0]
        device = x_list[0].device
        fusion_mask = self._build_fusion_mask(
            modality_presence, batch_size, device
        )
        fusion_mask = self._apply_layer_dropout(fusion_mask)

        if self.variational:
            means, logvars, z_list = [], [], []
            for encoder, x in zip(self.encoders, x_list):
                mean, logvar = encoder(x)
                means.append(mean)
                logvars.append(logvar)
                if self.training:
                    z = self.reparameterize(mean, logvar)
                else:
                    z = mean
                z_list.append(z)

            distribution_fusion = getattr(self.fuser, 'distribution_fusion', False)
            if distribution_fusion:
                z_fused = self.fuser(
                    torch.stack(z_list, dim=1),
                    modality_mask=fusion_mask,
                    means=torch.stack(means, dim=1),
                    logvars=torch.stack(logvars, dim=1),
                )
            else:
                means = self._mask_latent_list(means, fusion_mask)
                logvars = self._mask_latent_list(logvars, fusion_mask)
                z_list = self._mask_latent_list(z_list, fusion_mask)
                latent = torch.stack(z_list, dim=1)
                z_fused = self.fuser(latent, modality_mask=fusion_mask)
            if self.latent_dropout_layer is not None:
                z_fused = self.latent_dropout_layer(z_fused)
            return z_fused, means, logvars

        z_list = [encoder(x) for encoder, x in zip(self.encoders, x_list)]
        z_list = self._mask_latent_list(z_list, fusion_mask)
        latent = torch.stack(z_list, dim=1)
        z_fused = self.fuser(latent, modality_mask=fusion_mask)
        if self.latent_dropout_layer is not None:
            z_fused = self.latent_dropout_layer(z_fused)
        return z_fused

    def decode(self, z_fused: torch.Tensor) -> List[torch.Tensor]:
        """
        Decodes the fused latent representation into each omic's feature space.

        Returns:
            List[torch.Tensor]: List of reconstructed omic inputs.
        """
        return [decoder(z_fused) for decoder in self.decoders]

    def get_last_attention_map(self):
        getter = getattr(self.fuser, "get_last_attention_map", None)
        if getter is None:
            return None
        return getter()

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Applies the reparameterization trick for variational encoding.

        Returns:
            torch.Tensor: Sampled latent vector.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x_list, modality_presence=None):
        if self.variational:
            z_fused, means, logvars = self.encode(x_list, modality_presence=modality_presence)
            x_recons = self.decode(z_fused)
            return x_recons, means, logvars
        z_fused = self.encode(x_list, modality_presence=modality_presence)
        x_recons = self.decode(z_fused)
        return x_recons


'''Under deprecation...'''
# class BasicXAE(nn.Module):
#     """
#     Fixed architecture XAE for multi-omics toy problems.
#     Encodes each input omic separately, fuses latent representations,
#     and decodes omics from a shared structure.
#     """
#     def __init__(self,
#                  input_dims_list: List[int],
#                  fuser: Callable = fusions.MultiplicativeFusion,
#                  dropout_prob: float = 0.2,
#                  activation: Callable = nn.PReLU,
#                  layer_dropout: float = 0.5):
#         super().__init__()

#         self.input_dims_list = input_dims_list
#         self.fuser = fuser
#         self.layer_dropout = layer_dropout
#         self.dropout = nn.Dropout(dropout_prob)
#         self.activation = activation
#         self.encoders = nn.ModuleList()
#         self.decoders = nn.ModuleList()

#         for i in range(len(input_dims_list)):
#             encoder = nn.Sequential(
#                 nn.Linear(input_dims_list[i], 500), self.activation(), self.dropout,
#                 nn.Linear(500, 250)
#             )
#             self.encoders.append(encoder)

#             decoder = nn.Sequential(
#                 nn.Linear(250, 500), self.activation(), self.dropout,
#                 nn.Linear(500, input_dims_list[i])
#             )
#             self.decoders.append(decoder)

#     def apply_dropout(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
#         '''Apply dropout to a random omic in the list during training (with
#             zero masking)'''
#         if self.training:
#             random_dropout_index = torch.randint(len(x_list), (1,)).item()
#             mask = torch.zeros_like(x_list[random_dropout_index]).to(x_list[random_dropout_index].device)
#             x_list = list(x_list)
#             x_list[random_dropout_index] = mask
#         return x_list

#     def encode(self, x_list: List[torch.Tensor]) -> torch.Tensor:
#         if self.training and torch.rand(1).item() < self.layer_dropout:
#             x_list = self.apply_dropout(x_list)
#         z_list = []
#         for i in range(len(self.encoders)):
#             z_list.append(self.encoders[i](x_list[i]))
#         latent = torch.stack(z_list, dim=1)
#         z_fused = self.fuser(latent)
#         return z_fused

#     def decode(self, z_fused: torch.Tensor) -> List[torch.Tensor]:
#         x_recons = []
#         for i in range(len(self.decoders)):
#             x_recons.append(self.decoders[i](z_fused))
#         return x_recons

#     def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
#         z_fused = self.encode(x_list)
#         x_recons = self.decode(z_fused)
#         return x_recons


class BinaryClassifier(nn.Module):
    def __init__(self, input_dim):
        super(BinaryClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, input_dim//2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim//2, input_dim//4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim//4, input_dim//8),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim//8, 1), # logits are returned
        )

    def forward(self, x):
        '''Returns logits!'''
        return self.network(x)


class MulticlassClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super(MulticlassClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim // 4, input_dim // 8),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim // 8, num_classes),  # logits for each class
        )

    def forward(self, x):
        '''Returns raw logits for each class.'''
        return self.network(x)


class XVAEClassifierWrapper(nn.Module):
    def __init__(self, input_dims_list, latent_dim=250,
                 reduction=0.7,
                 variational=True,
                 denoising=True,
                 fuser: Callable = fusions.MultiplicativeFusion,
                 dropout_prob: float = 0.2,
                 layer_dropout: float = 0.5,
                 latent_dropout: float = 0.0,
                 activation: Callable = nn.PReLU,
                 constant_bottleneck: int = 0,
                 task_type: str = "binary",   # binary | multiclass | regression | survival
                 output_dim: int = 1,
                 asymmetry_factor: int = 1,
                 expose_modality_presence: bool = False,
                 apply_latent_modality_mask: bool = True,
                 head_type: str = "linear",
                 head_init_seed: int = None):
        super().__init__()
        self.task_type = task_type
        self.output_dim = output_dim
        self.head_type = str(head_type or "linear")
        # With a seed, the head is built from private RNG streams, so it starts
        # identical whatever the fusion operator.
        self.head_init_seed = head_init_seed
        self.variational = variational
        self.denoising = denoising
        self.expose_modality_presence = expose_modality_presence
        if denoising:
            self.noise_layer = layers.NoiseLayer(0, 0.1)
        self.xvae = XVAE(input_dims_list, latent_dim,
                         reduction=reduction,
                         variational=variational,
                         fuser=fuser,
                         dropout_prob=dropout_prob,
                         layer_dropout=layer_dropout,
                         latent_dropout=latent_dropout,
                         activation=activation,
                         constant_bottleneck=constant_bottleneck,
                         asymmetry_factor=asymmetry_factor,
                         apply_latent_modality_mask=apply_latent_modality_mask)

        head_input_dim = latent_dim
        if expose_modality_presence:
            head_input_dim += len(input_dims_list)
        self.predictive_head = self._build_head(head_input_dim)

    def _build_head(self, latent_dim):
        """Builds task-specific prediction head."""
        out_dim = 1
        if self.task_type in ("multiclass", "regression"):
            out_dim = int(self.output_dim)
        elif self.task_type in ("binary", "survival"):
            out_dim = 1
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")

        seed = self.head_init_seed
        if self.head_type == "linear":
            with fusions.seeded_init(
                fusions._offset_seed(seed, fusions.INIT_SEED_OFFSET_C)
            ):
                return nn.Linear(latent_dim, out_dim)
        if self.head_type == "joint_mlp":
            # C∘G, with the same G block as ``concat_mlp``.
            joint = fusions.JointNonlinearBlock(
                latent_dim,
                dropout=fusions.JOINT_BLOCK_DROPOUT,
                init_seed=fusions._offset_seed(seed, fusions.INIT_SEED_OFFSET_G),
            )
            with fusions.seeded_init(
                fusions._offset_seed(seed, fusions.INIT_SEED_OFFSET_C)
            ):
                classifier = nn.Linear(latent_dim, out_dim)
            return nn.Sequential(joint, classifier)
        if self.head_type == "mlp":
            # Sensitivity-only nonlinearity after fusion (not used in confirmatory).
            hidden = max(32, int(latent_dim) // 2)
            return nn.Sequential(
                nn.Linear(latent_dim, hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden, out_dim),
            )
        raise ValueError(f"Unknown head_type: {self.head_type!r}")

    def _attach_presence_features(self, latent_rep, modality_presence):
        if not self.expose_modality_presence or modality_presence is None:
            return latent_rep
        return torch.cat([latent_rep, modality_presence.float()], dim=-1)

    def forward(self, x_list, modality_presence=None, feature_masks=None):
        if self.denoising:
            x_list = self.noise_layer(x_list, feature_masks)
        if self.variational:
            latent_rep, means, logvars = self.xvae.encode(
                x_list, modality_presence=modality_presence
            )
        else:
            latent_rep = self.xvae.encode(x_list, modality_presence=modality_presence)
            means, logvars = None, None

        input_recon = self.xvae.decode(latent_rep)
        head_input = self._attach_presence_features(latent_rep, modality_presence)
        outcomes = self.predictive_head(head_input)
        return input_recon, outcomes, means, logvars

    def encode(self, x_list, modality_presence=None, feature_masks=None):
        if self.denoising:
            x_list = self.noise_layer(x_list, feature_masks)
        if self.variational:
            latent_rep, means, logvars = self.xvae.encode(
                x_list, modality_presence=modality_presence
            )
            return self._attach_presence_features(latent_rep, modality_presence)
        latent_rep = self.xvae.encode(x_list, modality_presence=modality_presence)
        return self._attach_presence_features(latent_rep, modality_presence)

    def predict(self, x_list, modality_presence=None, feature_masks=None):
        latent_rep = self.encode(
            x_list,
            modality_presence=modality_presence,
            feature_masks=feature_masks,
        )
        if isinstance(latent_rep, tuple):
            latent_rep = latent_rep[0]
        return self.predictive_head(latent_rep)

    def get_last_attention_map(self):
        return self.xvae.get_last_attention_map()
