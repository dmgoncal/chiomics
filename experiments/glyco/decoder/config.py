"""Command-line options of the factorized-decoder experiments.

The context-encoder defaults are those of the XVAE recipe tuned on TCGA.
"""

import argparse
import json
import os

from chiomics.common.constants import CPTAC_DIR, base_output_dir
from chiomics.common.utils import str2bool

DECODER_DIR = os.path.join(base_output_dir, "glyco", "decoder")
GLYCO_CACHE_DIR = os.path.join(DECODER_DIR, "cache")
GLYCO_RESULTS_DIR = os.path.join(DECODER_DIR, "results")


def add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cohorts",
        type=str,
        nargs="+",
        default=["pdac", "ov"],
        help="CPTAC cohorts with intact-glycoproteomics (currently: pdac, ov).",
    )
    parser.add_argument(
        "--tissue",
        type=str,
        default="tumor",
        choices=["tumor", "normal"],
        help="Tissue to use for every cohort listed in --cohorts.",
    )
    parser.add_argument(
        "--context-modalities",
        type=str,
        nargs="+",
        default=["rnaseq", "protein", "scnv"],
        help="Non-glyco omics used as the molecular-state context encoder input.",
    )
    parser.add_argument(
        "--min-observed-for-centering",
        type=int,
        default=2,
        help="Minimum detected glycoforms at a site (per sample) to compute a centered target.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=CPTAC_DIR,
        help="Directory containing the CPTAC tsv files.",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Path to read/write the cached training bundle (torch.save/load). "
        "Defaults to a name derived from --cohorts/--tissue under "
        f"{GLYCO_CACHE_DIR}.",
    )


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--site-embed-dim", type=int, default=64)
    parser.add_argument("--glycan-embed-dim", type=int, default=32)
    parser.add_argument("--bilinear-rank", type=int, default=32)
    parser.add_argument("--decoder-hidden-dim", type=int, default=128)
    parser.add_argument(
        "--context-variational", type=str2bool, default=False,
        help="If true, context XVAE samples z_s (requires KL via --divergence-target-weight). "
        "Default false: deterministic AE — avoids Stage-1 free-bits crushing glyco heads "
        "on the small PDAC n.",
    )
    # Context-encoder defaults from the tuned XVAE recipe.
    parser.add_argument("--context-reduction", type=float, default=0.419409)
    parser.add_argument("--context-dropout", type=float, default=0.081662)
    parser.add_argument("--context-layer-dropout", type=float, default=0.081165)
    parser.add_argument(
        "--latent-dropout", type=float, default=0.188218,
        help="Dropout on the fused context latent z_s (XVAE.latent_dropout). "
        "Default from the tuned XVAE recipe.",
    )
    parser.add_argument(
        "--fusion-type",
        type=str,
        default="custom_transformer_bottleneck",
        help="Context-encoder fusion from FUSION_MAP. Default: custom_transformer_bottleneck "
        "(framework CustomTransformerFusionBottleneck).",
    )
    parser.add_argument("--decoder-dropout", type=float, default=0.2)
    parser.add_argument("--reconstruct-context", type=str2bool, default=True)
    parser.add_argument(
        "--context-constant-bottleneck", type=int, default=512,
        help="Collapse wide omics (e.g. 15k-feature RNA-seq) to this width before "
        "the encoder/decoder cascade.",
    )


def add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8192)
    # Optimiser and KL defaults from the tuned XVAE recipe.
    parser.add_argument("--learning-rate", type=float, default=4.3e-5)
    parser.add_argument("--weight-decay", type=float, default=2.0e-6)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--detection-weight", type=float, default=1.0)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument(
        "--detection-only",
        type=str2bool,
        default=False,
        help="If true, force --value-weight 0 and treat the run as a "
        "detection-only experiment (value head still exists but is not trained).",
    )
    parser.add_argument("--context-recon-weight", type=float, default=0.5)
    parser.add_argument(
        "--domain-adversary-weight", type=float, default=0.0,
        help="0 disables the cohort-adversarial domain-invariance ablation.",
    )
    parser.add_argument(
        "--ablate-context",
        type=str2bool,
        default=False,
        help="If true, zero patient multi-omics context (and modality presence) "
        "during train/eval — feature-only intrinsic detectability ablation.",
    )
    parser.add_argument(
        "--ablate-gene-abundance",
        type=str2bool,
        default=False,
        help="If true, zero the gene-abundance decoder side channel and mark "
        "it missing — used with --ablate-context for a pure site+glycan model.",
    )
    parser.add_argument(
        "--kl-free-bits", type=float, default=0.904077,
        help="Minimum KL per latent dim in nats (free-bits clamp). "
        "Only used when "
        "--context-variational is true.",
    )
    parser.add_argument(
        "--divergence-target-weight", type=float, default=0.030075,
        help="Target KL weight after warmup. "
        "Set to 0 to disable KL regularization.",
    )
    parser.add_argument(
        "--divergence-warmup-start", type=int, default=0,
        help="Epoch to begin KL warmup (0-indexed).",
    )
    parser.add_argument(
        "--divergence-warmup-epochs", type=int, default=20,
        help="Number of epochs over which KL weight ramps 0 -> target.",
    )
    parser.add_argument(
        "--divergence-schedule-type",
        type=str,
        default="sigmoid",
        choices=["linear", "sigmoid", "exponential"],
        help="Shape of the KL warmup schedule.",
    )
    parser.add_argument("--value-loss-type", type=str, default="mse", choices=["mse", "smooth_l1"])
    parser.add_argument(
        "--checkpoint-metric",
        type=str,
        default="total",
        choices=["total", "value_r2", "detection_auc", "detection_ap"],
        help="Metric used to pick the best checkpoint and drive early stopping. "
        "'total' = combined val loss (default); 'value_r2' = highest "
        "val value R²; 'detection_auc' / 'detection_ap' = highest val detection "
        "metric (preferred for --detection-only runs).",
    )
    parser.add_argument(
        "--use-site-glycan-mean-prior",
        type=str2bool,
        default=False,
        help="If true, feed the train-fold per-(site, glycan) mean centered "
        "value into the decoder as an auxiliary feature (fold-safe; 0 for "
        "unseen pairs). Separates 'relearn the population baseline' from "
        "'add patient-specific signal'.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--transfer-eval-cohort", type=str, default=None,
        help="Gate 2 protocol: train on --cohorts, then additionally evaluate "
        "(zero-shot) on all samples of this cohort even if it was excluded "
        "from --cohorts entirely.",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=GLYCO_RESULTS_DIR)


def parse_prepare_data_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse and cache the glycosylation training bundle."
    )
    add_data_args(parser)
    return parser.parse_args(argv)


def parse_train_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the factorized glycosylation decoder."
    )
    add_data_args(parser)
    add_model_args(parser)
    add_train_args(parser)
    return parser.parse_args(argv)


def parse_baseline_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score the references on the split used by fit."
    )
    add_data_args(parser)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--svd-components", type=int, default=10)
    parser.add_argument(
        "--transfer-eval-cohort", type=str, default=None,
        help="Score baselines on this held-out cohort too (as in fit).",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=GLYCO_RESULTS_DIR)
    return parser.parse_args(argv)


def load_fusion_kwargs(raw: str) -> dict:
    return json.loads(raw) if raw else {}
