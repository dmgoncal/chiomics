import torch
import torch.nn as nn
from typing import Callable, Optional, Tuple
from copy import deepcopy
import torch.nn.functional as F


# Bounds for the encoder's predicted log-variance. Clamping keeps exp(logvar)
# and exp(0.5*logvar) well inside the fp16 range (max ~6.5e4), so KL / the
# reparameterization trick stay finite under AMP autocast instead of producing
# inf/NaN ("KL explosion"). exp(10) ~= 2.2e4 < 6.5e4.
LOGVAR_MIN = -10.0
LOGVAR_MAX = 10.0


################################
### Autoencoder Basic Layers ###
################################

class Encoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, reduction: float = 0.7,
                 variational: bool = False, dropout_prob: float = 0.0,
                 activation: Callable = nn.PReLU,
                 constant_bottleneck: int = 0):
        """
        Encoder network for dimensionality reduction.

        Args:
            input_dim (int): Input dimensionality.
            latent_dim (int): Latent space dimensionality.
            reduction (float): Factor by which layer sizes reduce.
            variational (bool): Flag value to switch between variational and
                vanilla AE.
            dropout_prob (Optional[float]): Probability for dropout. If zero,
                no dropout is applied.
            activation (Callable): Activation function for hidden layers.
        """
        super(Encoder, self).__init__()

        if input_dim <= 0 or latent_dim <= 0:
            raise ValueError("input_dim and latent_dim must be positive " +
                             "integers.")
        if not (0 < reduction < 1):
            raise ValueError("Reduction factor must be between 0 and 1.")
        if not (0 <= dropout_prob <= 1):
            raise ValueError("dropout_prob must be between 0 and 1.")

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.reduction = reduction
        self.variational = variational
        self.dropout_prob = dropout_prob
        self.dropout = nn.Dropout(dropout_prob)
        self.activation = activation()
        self.constant_bottleneck = constant_bottleneck

        self.encoder = nn.ModuleList()
        current_dim = input_dim

        if constant_bottleneck > 0:
            self.encoder.append(nn.Linear(current_dim, constant_bottleneck))
            current_dim = constant_bottleneck

        while current_dim * reduction > latent_dim:
            next_dim = int(current_dim * reduction)
            self.encoder.append(nn.Linear(current_dim, next_dim))
            current_dim = next_dim
        if len(self.encoder) == 0:
            self.encoder.append(nn.Linear(current_dim, latent_dim))
            current_dim = latent_dim
        if variational:
            self.latent_mean = nn.Linear(current_dim, latent_dim)
            self.latent_logvar = nn.Linear(current_dim, latent_dim)
        else:
            self.encoder.append(nn.Linear(current_dim, latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Encoded tensor of shape (batch_size, latent_dim).
        """
        h = x
        # Apply all encoder layers except the last
        for layer in self.encoder[:-1]:
            h = self.activation(layer(h))
            h = self.dropout(h)

        # Handle the last layer
        last_layer = self.encoder[-1]
        h = last_layer(h)

        if self.variational:
            mean = self.latent_mean(h)
            logvar = self.latent_logvar(h)
            # AMP-safe: bound logvar so exp() cannot overflow fp16 and blow up KL.
            logvar = torch.clamp(logvar, min=LOGVAR_MIN, max=LOGVAR_MAX)
            return mean, logvar
        else:
            return h


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int,
                 expansion: float = 0.7, variational: bool = False,
                 dropout_prob: float = 0.0, activation: Callable = nn.PReLU,
                 constant_bottleneck: int = 0):
        """
        Decoder network for reconstructing data from latent space.

        Args:
            latent_dim (int): Latent space dimensionality.
            output_dim (int): Output dimensionality (should match the
                input_dim of the encoder).
            expansion (float): Width ratio between consecutive layers (mirrors
                the encoder's reduction).
            variational (bool): Flag value to switch between variational and
                vanilla AE.
            dropout_prob (Optional[float]): Probability for dropout. If zero,
                no dropout is applied.
            activation (Callable): Activation function for hidden layers.
            constant_bottleneck (int): When > 0, the geometric expansion
                cascade stops at this width and a single final linear layer
                maps it to ``output_dim``, mirroring ``Encoder``'s initial
                bottleneck. Without this, expanding all the way to a wide
                ``output_dim`` (e.g. >10k raw omics features) makes the
                cascade's last hidden layer nearly as wide as ``output_dim``,
                which is parameter- and memory-prohibitive. Default 0 keeps
                the original unbounded cascade (no behavior change).
        """
        super(Decoder, self).__init__()

        if latent_dim <= 0 or output_dim <= 0:
            raise ValueError("latent_dim and output_dim must be positive " +
                             "integers.")
        if not (0 < expansion < 1):
            raise ValueError("Expansion factor must be between 0 and 1 " +
                             "(i.e., same as reduction).")
        if not (0 <= dropout_prob <= 1):
            raise ValueError("dropout_prob must be between 0 and 1.")

        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.expansion = expansion
        self.variational = variational
        self.dropout_prob = dropout_prob
        self.dropout = nn.Dropout(dropout_prob)
        self.activation = activation()
        self.constant_bottleneck = constant_bottleneck

        cascade_output_dim = output_dim
        if constant_bottleneck > 0 and constant_bottleneck < output_dim:
            cascade_output_dim = constant_bottleneck

        layers = []
        current_dim = cascade_output_dim
        while current_dim * expansion > latent_dim:
            next_dim = int(current_dim * expansion)
            layers.append(nn.Linear(next_dim, current_dim))
            current_dim = next_dim
        layers.append(nn.Linear(latent_dim, current_dim))

        # Reverse first (latent -> ... -> cascade_output_dim in forward order),
        # *then* append the final bottleneck -> output_dim expansion so it
        # lands last, mirroring Encoder's bottleneck landing first.
        ordered_layers = layers[::-1]
        if cascade_output_dim < output_dim:
            ordered_layers.append(nn.Linear(cascade_output_dim, output_dim))

        self.decoder = nn.ModuleList(ordered_layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the decoder.

        Args:
            z (torch.Tensor): Input tensor of
                shape (batch_size, latent_dim).

        Returns:
            torch.Tensor: Reconstructed tensor of
                shape (batch_size, output_dim).
        """
        h = z
        for i, layer in enumerate(self.decoder):
            if i == len(self.decoder) - 1:
                return layer(h)  # No activation or dropout for the last layer
            h = self.activation(layer(h))
            h = self.dropout(h)


################################################
### Modality mask utilities                  ###
################################################

def compute_modality_presence(feature_masks):
    """
    Derive per-sample modality presence from per-feature masks.

    Args:
        feature_masks: list of tensors [batch, features], 1 = observed.

    Returns:
        Tensor [batch, n_modalities] with 1.0 where the modality has at
        least one observed feature for that sample.
    """
    return torch.stack(
        [(mask > 0).any(dim=1).float() for mask in feature_masks],
        dim=1,
    )


def preprocess_modalities(raw_x, device):
    """
    Move inputs to device, build feature masks, zero-fill NaNs, and derive
    per-sample modality presence.

    Returns:
        clean_x, feature_masks, modality_presence
    """
    clean_x = []
    feature_masks = []
    for xi in raw_x:
        xi = xi.to(device)
        if not xi.is_floating_point():
            xi = xi.float()
        mask = (~torch.isnan(xi)).float()
        feature_masks.append(mask)
        clean_x.append(torch.nan_to_num(xi, nan=0.0))
    modality_presence = compute_modality_presence(feature_masks)
    return clean_x, feature_masks, modality_presence


def apply_modality_mask_to_latent(latent, presence):
    """Zero a per-modality latent tensor for absent samples. latent: [B, D]."""
    if presence is None:
        return latent
    present = presence.unsqueeze(-1) > 0
    return torch.where(present, latent, torch.zeros_like(latent))


################################################
### Denoising Autoencoder Noise-adding Layer ###
################################################

class NoiseLayer(nn.Module):
    def __init__(self, mean=0.0, std=0.1):
        super().__init__()
        self.mean = mean
        self.std = std

    def forward(self, x_list, feature_masks=None):
        if not self.training:
            return x_list

        noisy = []
        for i, x in enumerate(x_list):
            noise = torch.normal(
                mean=torch.full_like(x, self.mean),
                std=torch.full_like(x, self.std),
            )
            if feature_masks is not None:
                noise = noise * feature_masks[i]
            noisy.append(x + noise)
        return noisy


##################################
### Custom Tansformer Encoders ###
##################################

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        batch_first: bool = True,
        norm_first: bool = True,
    ):
        super().__init__()
        self.norm_first = bool(norm_first)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=batch_first
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if activation == "relu":
            self.activation = F.relu
        elif activation == "gelu":
            self.activation = F.gelu
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_first:
            src_norm = self.norm1(src)
            attn_output, attn_weights = self.self_attn(
                src_norm, src_norm, src_norm,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            src = src + self.dropout1(attn_output)
            ff = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(src)))))
            src = src + self.dropout2(ff)
            return src, attn_weights

        attn_output, attn_weights = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        src = self.norm1(src + self.dropout1(attn_output))
        ff = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff))
        return src, attn_weights


class CustomTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: CustomTransformerEncoderLayer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        attn_weights_all_layers = []
        output = src
        for layer in self.layers:
            output, attn_weights = layer(
                output, src_mask=mask, src_key_padding_mask=src_key_padding_mask
            )
            attn_weights_all_layers.append(attn_weights)
        return output, attn_weights_all_layers