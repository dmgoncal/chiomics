"""Paths, registries and shared defaults.

Data are read from ``CHIOMICS_DATA_DIR`` (default ``<repo>/data``) and outputs
are written under ``CHIOMICS_OUTPUT_DIR`` (default ``<repo>/outputs``).
"""

import errno
import os
from functools import partial

import torch

import chiomics.learning.fusions as fusions

package_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../"))
data_root = os.path.abspath(os.getenv("CHIOMICS_DATA_DIR", os.path.join(package_root, "data")))
base_output_dir = os.path.abspath(
    os.getenv("CHIOMICS_OUTPUT_DIR", os.path.join(package_root, "outputs"))
)

PLOT_DIR = os.path.join(base_output_dir, "figures")
MODELS_DIR = os.path.join(base_output_dir, "models")
RESULTS_DIR = os.path.join(base_output_dir, "results")
EMBEDDINGS_DIR = os.path.join(base_output_dir, "embeddings")
PANCAN_CACHE_DIR = os.path.join(base_output_dir, "pancan_cache")
LOG_FILE_PATH = os.path.join(base_output_dir, "app.log")

# LinkedOmics TCGA matrices, CPTAC matrices and PanCancer Atlas matrices.
TCGA_DIR: str = os.path.join(data_root, "tcga")
CPTAC_DIR: str = os.path.join(data_root, "cptac")
PANCAN_DIR: str = os.path.join(data_root, "pancan")


def ensure_writable_dir(path: str) -> bool:
    """Create *path* when permitted; return whether it is writable."""
    try:
        os.makedirs(path, exist_ok=True)
        return os.access(path, os.W_OK)
    except OSError:
        return False


def resolve_output_path(path: str) -> str:
    """Map a relative path under the output root."""
    if os.path.isabs(path):
        return path
    return os.path.join(base_output_dir, path)


def ensure_parent_dir(file_path: str) -> None:
    """Create the parent directory of an output file; refuse bare file names."""
    if not os.path.isabs(file_path):
        if os.path.dirname(file_path) == "":
            raise ValueError(
                f"Refusing to write to an implicit working-directory path: {file_path!r}"
            )
        file_path = resolve_output_path(file_path)
    parent = os.path.dirname(os.path.abspath(file_path))
    if not ensure_writable_dir(parent):
        raise OSError(errno.EROFS, "Output parent directory is not writable", parent)


def log_file_enabled() -> bool:
    """Whether ``LOG_FILE_PATH`` can be written."""
    parent = os.path.dirname(LOG_FILE_PATH)
    if os.path.isdir(parent):
        return os.access(parent, os.W_OK)
    return ensure_writable_dir(parent)


if ensure_writable_dir(base_output_dir):
    for _output_dir in (
        PLOT_DIR, MODELS_DIR, RESULTS_DIR, EMBEDDINGS_DIR, PANCAN_CACHE_DIR,
    ):
        ensure_writable_dir(_output_dir)

DEFAULT_NAN_THRESHOLD = 0.05
DEFAULT_VAR_THRESHOLD = 0.2
EXTREME_VALUE_CLIP = 1e10

FUSION_MAP = {
    # Pooling and weighting
    "concat": fusions.ConcatenationFusion,
    "avg": fusions.AverageFusion,
    "max": fusions.MaximumFusion,
    "additive": fusions.AdditiveFusion,
    "learned_weighted": fusions.LearnedWeightedFusion,
    # Joint nonlinear and multiplicative
    "concat_mlp": fusions.ConcatMLPFusion,
    "multiplicative": fusions.MultiplicativeFusion,
    "affine_product_rms": fusions.AffineProductRMSFusion,
    "lowrank_bilinear": fusions.LowRankBilinearFusion,
    # Content-dependent pooling
    "shared_linear_softattn": partial(fusions.SoftAttentionPoolingFusion, scoring_mode="shared_linear"),
    "shared_mlp_softattn": partial(fusions.SoftAttentionPoolingFusion, scoring_mode="shared_mlp"),
    "modality_linear_softattn": partial(fusions.SoftAttentionPoolingFusion, scoring_mode="modality_linear"),
    "modality_mlp_softattn": partial(fusions.SoftAttentionPoolingFusion, scoring_mode="modality_mlp"),
    "learned_query_attn": fusions.LearnedQueryAttentionFusion,
    # Token mixing
    "self_attn": fusions.SelfAttentionFusion,
    "transformer": fusions.TransformerFusion,
    "transformer_bottleneck": fusions.TransformerFusionBottleneck,
    "custom_transformer_bottleneck": fusions.CustomTransformerFusionBottleneck,
    "transformer_shared_cls": fusions.TransformerFusionSharedCLS,
    "transformer_indiv_cls": fusions.TransformerFusionIndividualCLS,
    "hierarchical": fusions.HierarchicalAttention,
    "modular": fusions.ModularHierarchicalAttention,
    # Distribution-level (inference-model variants)
    "moe": fusions.MixtureOfExpertsFusion,
    "poe": fusions.GaussianProductOfExpertsFusion,
}

ACTIVATION_MAP = {
    "tanh": torch.nn.Tanh,
    "relu": torch.nn.ReLU,
    "sigmoid": torch.nn.Sigmoid,
    "gelu": torch.nn.GELU,
    "silu": torch.nn.SiLU,
    "prelu": torch.nn.PReLU,
    "leaky_relu": torch.nn.LeakyReLU,
    "elu": torch.nn.ELU,
    "selu": torch.nn.SELU,
    "softplus": torch.nn.Softplus,
}

# Third-party loggers silenced by the CLI.
SILENCED_PACKAGES = ["umap", "numba", "llvmlite", "matplotlib", "PIL", "asyncio"]

PERFORMANCE_STRATEGY = "min"

# ``constant_bottleneck`` used by ``--mode local`` when the flag is omitted:
# caps the first and last linear layers so full-width omics fit on one GPU.
LOCAL_CONSTANT_BOTTLENECK = 1000

TRAIN_TEST_SPLIT = 0.2

from chiomics.learning.losses import CoxPHLoss, KLDivergence  # noqa: E402

LOSS_FUNCTIONS = {
    "recon": torch.nn.MSELoss(),
    "cls": torch.nn.BCEWithLogitsLoss(),
    "cox": CoxPHLoss(),
    "kl": KLDivergence(),
}
