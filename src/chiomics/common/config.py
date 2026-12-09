import argparse
import sys
from chiomics.common.utils import str2bool
import logging
from logging.handlers import RotatingFileHandler
import json
from chiomics.common.constants import (
    FUSION_MAP,
    LOCAL_CONSTANT_BOTTLENECK,
    LOG_FILE_PATH,
    ensure_parent_dir,
    log_file_enabled,
)


def setup_logger():
    """Configure root logging: always console; file only when a writable path is configured."""
    logger = logging.getLogger()
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file_enabled():
        try:
            ensure_parent_dir(LOG_FILE_PATH)
            file_handler = RotatingFileHandler(
                LOG_FILE_PATH, maxBytes=10**6, backupCount=3,
            )
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            logging.getLogger(__name__).warning(
                "File logging disabled; %s is not writable.", LOG_FILE_PATH,
            )

    return logger


def _flag_was_passed(argv, flag: str) -> bool:
    """True when ``flag`` or ``flag=value`` appears in the parse argv."""
    tokens = list(argv) if argv is not None else sys.argv[1:]
    prefix = flag + "="
    return any(tok == flag or tok.startswith(prefix) for tok in tokens)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a cross-omics autoencoder experiment (XVAE framework)."
    )

    # === General ===
    parser.add_argument(
        "-p", "--projects",
        type=str,
        nargs="+",
        required=True,
        help="TCGA project(s) to use (e.g., COAD KIRC LUAD).",
    )
    parser.add_argument(
        "-l", "--layers",
        type=str,
        nargs="+",
        default=[""],
        help="Omics layers to use.",
    )
    parser.add_argument(
        "-o", "--outcome",
        type=str,
        nargs="+",
        default=["Survival status (1, dead; 0, alive)"],
        help="One or more clinical variables to predict.",
    )
    parser.add_argument(
        "-s", "--seed",
        type=int,
        default=42,
        help="Torch seed for reproducibility (model init when --split_seed is set).",
    )
    parser.add_argument(
        "--split_seed",
        type=int,
        default=None,
        help=(
            "Optional seed for train/val/test splitting. When set, data splits use "
            "this value and --seed only controls model initialization. When omitted, "
            "splits and init both derive from --seed."
        ),
    )
    parser.add_argument(
        "-m", "--mode",
        type=str.lower,
        choices=["local", "remote"],
        default="local",
        help=(
            "Execution mode. local defaults --constant_bottleneck="
            f"{LOCAL_CONSTANT_BOTTLENECK} on encoder/decoder first/last "
            "linears when --constant_bottleneck is omitted (full omics width "
            "is still loaded). An explicit --constant_bottleneck is honoured. "
            "remote leaves --constant_bottleneck unchanged."
        ),
    )

    # === Model architecture ===
    parser.add_argument(
        "--latent",
        type=int,
        default=500,
        help="Latent layer size.",
    )
    parser.add_argument(
        "--reduction",
        type=float,
        default=0.7,
        help="Encoder/Decoder compression/decompression rate.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout probability for intermediate layers.",
    )
    parser.add_argument(
        "--layer_dropout",
        type=float,
        default=0.5,
        help="Dropout probability for layer connections.",
    )
    parser.add_argument(
        "--latent_dropout",
        type=float,
        default=0.0,
        help="Dropout probability applied to fused latent representation.",
    )
    parser.add_argument(
        "--fusion_type",
        type=str,
        default="custom_transformer_bottleneck",
        choices=list(FUSION_MAP.keys()),
        help=(
            "Fusion architecture to combine multimodal latent vectors. "
            f"Available: {list(FUSION_MAP.keys())}"
        ),
    )
    parser.add_argument(
        "--fusion_kwargs",
        type=json.loads,
        default="{}",
        help=(
            "JSON dict of kwargs passed to the fusion module. "
            "Example: --fusion_kwargs '{\"num_layers\": 2, \"dropout\": 0.1}'"
        ),
    )
    parser.add_argument(
        "--activation",
        type=str.lower,
        choices=["tanh"],
        default="tanh",
        help="Activation function to use in neural architecture.",
    )

    # === Experimental options ===
    parser.add_argument(
        "--variational",
        type=str2bool,
        default=False,
        help="Use variational inference (KL divergence).",
    )
    parser.add_argument(
        "--missing_values",
        type=str2bool,
        default=False,
        help="Allow missing values in dataset creation (maximizes data use).",
    )
    parser.add_argument(
        "--classification",
        type=str2bool,
        default=False,
        help="Include classification head (composite loss).",
    )
    parser.add_argument(
        "--denoising",
        type=str2bool,
        default=False,
        help="Enable denoising autoencoder behavior.",
    )
    parser.add_argument(
        "--expose_modality_presence",
        type=str2bool,
        default=False,
        help=(
            "Concatenate per-sample modality-presence indicators to the fused "
            "latent before the predictive head (for intentional missingness use)."
        ),
    )
    parser.add_argument(
        "--serialize",
        type=str2bool,
        default=False,
        help="Whether to serialize the trained model.",
    )
    parser.add_argument(
        "--checkpoint_stem",
        type=str,
        default=None,
        help=(
            "Optional basename (without .pth) for the serialized checkpoint. "
            "Only used when --serialize True and --cv_splits 1. When unset, "
            "a short hash of the model config is used."
        ),
    )
    parser.add_argument(
        "--evaluate_clinical_probes",
        type=str2bool,
        default=True,
        help=(
            "Run post-training clinical variable probes on final embeddings "
            "during evaluate stage."
        ),
    )
    parser.add_argument(
        "--evaluate_missing_modality_robustness",
        type=str2bool,
        default=False,
        help=(
            "Run missing-modality robustness evaluation (synthetic dropout + "
            "natural missingness splits) during post-training evaluation."
        ),
    )
    parser.add_argument(
        "--run_post_eval",
        type=str2bool,
        default=True,
        help="Run post-training evaluation suite (UMAP, clustering, probes). Set False for fast screening.",
    )
    parser.add_argument(
        "--evaluate_head",
        type=str2bool,
        default=True,
        help="Evaluate model prediction head during post-training evaluation.",
    )
    parser.add_argument(
        "--selection_metric",
        type=str,
        choices=("val_f1", "val_cls", "composite_loss"),
        default="val_f1",
        help=(
            "Which validation signal drives the SelectionCallback restore used for "
            "evaluation. 'val_f1' restores best validation head F1/C-index. "
            "'val_cls' restores lowest validation task loss (CE / Cox). "
            "'composite_loss' leaves train_model's early_stop_metric checkpoint."
        ),
    )
    parser.add_argument(
        "--evaluate_probes",
        type=str2bool,
        default=True,
        help="Evaluate embedding linear probes during post-training evaluation.",
    )
    parser.add_argument(
        "--evaluate_mlp_probe",
        type=str2bool,
        default=False,
        help="Also fit a held-out MLP probe on z.",
    )
    parser.add_argument(
        "--latents_path",
        type=str,
        default=None,
        help="Write fit/val/test fused latents, labels and sample ids to this .npz.",
    )
    parser.add_argument(
        "--evaluate_modality_probes",
        type=str2bool,
        default=False,
        help="Probe the concatenated per-modality embeddings.",
    )
    parser.add_argument(
        "--run_explainability",
        type=str2bool,
        default=True,
        help="Run Integrated Gradients explainability after evaluation.",
    )
    parser.add_argument(
        "--plot_training_curves",
        type=str2bool,
        default=True,
        help="Plot per-epoch training and validation curves.",
    )
    parser.add_argument(
        "--constant_bottleneck",
        type=int,
        default=0,
        help=(
            "Initial/final linear bottleneck width for all omics encoders "
            f"and decoders. When omitted under --mode local, defaults to "
            f"{LOCAL_CONSTANT_BOTTLENECK}. Pass 0 to disable. Remote default is 0."
        ),
    )
    parser.add_argument(
        "--max_features_per_omic",
        type=int,
        default=0,
        help=(
            "Keep the top-N features by train-fold variance in each modality "
            "after missingness/constant filters (label-free). 0 disables "
            "top-N ranking and keeps the absolute VarianceThreshold cutoffs. "
            "Default: 0."
        ),
    )
    parser.add_argument(
        "--task_type",
        type=str,
        default='binary',
        help=""
    )
    parser.add_argument(
        "--output_dim",
        type=int,
        default=1,
        help=""
    )
    parser.add_argument(
        "--head_type",
        type=str,
        choices=["linear", "mlp", "joint_mlp"],
        default="linear",
        help=(
            "Predictive head after fusion. linear = C; joint_mlp = C∘G with the "
            "same G block as concat_mlp; mlp = one 64-wide hidden layer."
        ),
    )
    parser.add_argument(
        "--head_init_seed",
        type=int,
        default=None,
        help=(
            "Build the head (and seeded fusion modules) from a private RNG stream "
            "derived from this seed, identical whatever the fusion operator."
        ),
    )
    parser.add_argument(
        "--asymmetry_factor",
        type=int,
        default=1,
        help=""
    )

    # === Training ===
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Maximum number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,  # 16
        help="Batch size for DataLoader.",
    )
    parser.add_argument(
        "--optimizer",
        type=str.lower,
        choices=("adam", "adamw"),
        default="adam",
        help="Optimizer family. AdamW uses decoupled weight decay.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate for the chosen optimizer.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=5e-4,
        help="Weight decay (L2 for Adam; decoupled for AdamW).",
    )
    parser.add_argument(
        "--fusion_learning_rate",
        type=float,
        default=None,
        help=(
            "Optional higher LR for LearnedWeightedFusion logits only. "
            "When unset, those scalars share --learning_rate."
        ),
    )
    parser.add_argument(
        "--fusion_weight_decay",
        type=float,
        default=None,
        help=(
            "Optional weight decay for LearnedWeightedFusion logits. "
            "When unset with --fusion_learning_rate, defaults to the "
            "backbone --weight_decay; pass 0.0 to disable."
        ),
    )
    parser.add_argument(
        "--early_stop_metric",
        type=str,
        choices=("selection_total", "val_cls", "val_recon", "none"),
        default="selection_total",
        help=(
            "Validation scalar for ReduceLROnPlateau, early stopping, and the "
            "default checkpoint restore inside train_model. 'none' disables "
            "early stopping (fixed epoch budget)."
        ),
    )
    parser.add_argument(
        "--lr_scheduler_factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau multiplicative factor.",
    )
    parser.add_argument(
        "--lr_scheduler_patience",
        type=int,
        default=5,
        help="Number of epochs with no improvement before reducing learning rate.",
    )
    parser.add_argument(
        "--lr_scheduler_threshold",
        type=float,
        default=1e-4,
        help="Minimum change in monitored metric to qualify as an improvement for scheduler.",
    )
    parser.add_argument(
        "--lr_scheduler_min_lr",
        type=float,
        default=1e-6,
        help="Lower bound on the learning rate for ReduceLROnPlateau.",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=12,
        help="Number of epochs with no validation improvement before early stopping.",
    )
    parser.add_argument(
        "--early_stop_warmup_epochs",
        type=int,
        default=0,
        help="Number of initial epochs to skip before early stopping starts checking.",
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes (default 0 to avoid multiprocessing issues).",
    )
    parser.add_argument(
        "--cv_splits",
        type=int,
        default=5,
        help="Number of stratified cross-validation splits. Use 1 to disable CV.",
    )
    parser.add_argument(
        "--cv_val_ratio",
        type=float,
        default=0.25,
        help="Validation ratio taken from each fold's training partition.",
    )
    parser.add_argument(
        "--train_subsample_frac",
        type=float,
        default=1.0,
        help=(
            "Fraction of each outer-train fold's labeled samples to keep "
            "(stratified, nested across fractions, >=2 per class). The outer "
            "test fold is unchanged. Requires --cv_splits > 1 and the standard "
            "split mode. Default 1.0 (no subsampling)."
        ),
    )
    parser.add_argument(
        "--holdout_ids",
        type=str,
        default=None,
        help=(
            "Optional path to a JSON file of permanently held-out sample IDs "
            "(JSON list of hold-out patient/sample IDs). When set, those "
            "samples are excluded from training and cross-validation."
        ),
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        choices=("standard", "loco"),
        default="standard",
        help=(
            "Data split strategy. 'standard' uses stratified hold-out / K-fold. "
            "'loco' trains on all cohorts except --loco_cohort and tests on that cohort."
        ),
    )
    parser.add_argument(
        "--loco_cohort",
        type=str,
        default=None,
        help="Held-out cancer cohort when --split_mode loco.",
    )
    parser.add_argument(
        "--survival_time_col",
        type=str,
        default="overall_survival",
        help=(
            "Clinical column used as follow-up time when --task_type survival. "
            "Event indicator comes from --outcome (e.g. status_h)."
        ),
    )
    parser.add_argument(
        "--umap_mode",
        type=str.lower,
        choices=["test", "all", "train_test"],
        default="train_test",
        help=(
            "UMAP plotting strategy: 'test' uses test embeddings only, "
            "'all' uses all samples, 'train_test' fits on train and transforms test."
        ),
    )
    parser.add_argument(
        "--parallelism",
        type=str.lower,
        choices=["auto", "single", "data_parallel", "ddp"],
        default="auto",
        help=(
            "Execution strategy for model parallelism. "
            "'auto' uses single-process on CPU or one visible GPU, and DDP when multiple GPUs are visible."
        ),
    )
    parser.add_argument(
        "--devices",
        type=int,
        default=None,
        help=(
            "Number of visible CUDA devices to use for single-node DDP self-spawn. "
            "Ignored on CPU, single-GPU runs, or when launched with torchrun."
        ),
    )
    parser.add_argument(
        "--ddp_backend",
        type=str.lower,
        choices=["nccl", "gloo"],
        default="nccl",
        help="Process-group backend to use when running DDP.",
    )
    parser.add_argument(
        "--ddp_find_unused_parameters",
        type=str2bool,
        default=True,
        help="Pass find_unused_parameters to DistributedDataParallel. Keep enabled for rank-dependent graphs or batches without labels.",
    )

    # === Loss weighting & scheduling ===
    parser.add_argument(
        "--divergence_target_weight",
        type=float,
        default=0.1,
        help="Target weight for the selected divergence component (KL or MMD). Default: 0.1.",
    )
    parser.add_argument(
        "--divergence_mode",
        type=str,
        default="kl",
        choices=["kl", "mmd", "none"],
        help="Divergence component to use: 'kl', 'mmd', or 'none'.",
    )
    parser.add_argument(
        "--recon_loss_weight",
        type=float,
        default=1.0,
        help="Multiplier for reconstruction loss to scale its impact relative to classification/divergence. Default: 1.0.",
    )
    parser.add_argument(
        "--recon_loss_type",
        type=str.lower,
        choices=["mse", "smooth_l1"],
        default="mse",
        help="Reconstruction loss function to use: 'mse' or 'smooth_l1'. Default: mse.",
    )
    parser.add_argument(
        "--mutation_recon_loss",
        type=str.lower,
        choices=["mse", "bce", "weighted_bce", "focal"],
        default="focal",
        help=(
            "Observation model for mutation modalities: mse, bce, weighted_bce, or focal. "
            "Ignored when mutation is not among --layers. Default: focal "
            "(prevalence-matched alpha via --mutation_focal_alpha < 0)."
        ),
    )
    parser.add_argument(
        "--mutation_focal_gamma",
        type=float,
        default=2.0,
        help="Focal-loss gamma for mutation recon when --mutation_recon_loss=focal. Default: 2.0.",
    )
    parser.add_argument(
        "--mutation_focal_alpha",
        type=float,
        default=-1.0,
        help=(
            "Focal-loss positive-class alpha when --mutation_recon_loss=focal. "
            "Use <0 (default) to set alpha = 1 - train-fold mutation prevalence."
        ),
    )
    parser.add_argument(
        "--cls_loss_weight",
        type=float,
        default=1.0,
        help="Multiplier for classification loss to scale its impact relative to reconstruction/divergence. Default: 1.0.",
    )
    parser.add_argument(
        "--contrastive_loss_weight",
        type=float,
        default=0.1,
        help="Multiplier for contrastive loss to scale its impact relative to other losses. Default: 0.1.",
    )
    parser.add_argument(
        "--cls_warmup_start",
        type=int,
        default=0,
        help="Epoch to start classification loss warmup. Default: 0.",
    )
    parser.add_argument(
        "--cls_warmup_epochs",
        type=int,
        default=3,
        help="Number of epochs for classification loss linear warmup. Default: 3.",
    )
    parser.add_argument(
        "--divergence_warmup_start",
        type=int,
        default=0,
        help="Epoch to start divergence warmup. Default: 0.",
    )
    parser.add_argument(
        "--divergence_warmup_epochs",
        type=int,
        default=0,
        help="Number of epochs for divergence warmup (0->target weight). Default: 0 (disabled).",
    )
    parser.add_argument(
        "--kl_free_bits",
        type=float,
        default=0.0,
        help="Minimum KL per latent dimension in nats (free bits regularization). Default: 0.0 (disabled).",
    )
    parser.add_argument(
        "--kl_normalization",
        type=str,
        choices=["per_feature", "sum"],
        default="per_feature",
        help=(
            "How the per-omic KL enters the loss. per_feature (default) divides "
            "the summed KL by the omic's feature count, matching the "
            "feature-averaged reconstruction (beta=1 is the ELBO). sum uses the "
            "raw summed KL."
        ),
    )
    parser.add_argument(
        "--scheduler_respect_warmup",
        action="store_true",
        default=False,
        help=(
            "Do not step the ReduceLROnPlateau scheduler before the early-stopping "
            "warmup (e.g. during an unsupervised phase set by --cls_warmup_start)."
        ),
    )
    parser.add_argument(
        "--selection_respect_warmup",
        action="store_true",
        default=False,
        help=(
            "Make the automatic val_f1/val_cls checkpoint-selection callback "
            "ignore epochs before the early-stopping warmup (which is extended "
            "to the end of any divergence warmup), the same gate train_model "
            "uses for its own checkpoint."
        ),
    )
    parser.add_argument(
        "--divergence_schedule_type",
        type=str.lower,
        choices=["linear", "sigmoid", "exponential"],
        default="linear",
        help="Divergence schedule shape: 'linear', 'sigmoid', or 'exponential'. Default: linear.",
    )
    parser.add_argument(
        "--clip_grad_norm",
        type=float,
        default=1.0,
        help="Max global gradient norm for clipping (0.0 disables). Default: 1.0.",
    )
    parser.add_argument(
        "--use_amp",
        type=str2bool,
        default=True,
        help=(
            "Enable Automatic Mixed Precision (AMP) on CUDA. "
            "Set False for full-precision runs (e.g. debugging numerical instability). "
            "Default: True."
        ),
    )
    args = parser.parse_args(argv)
    if args.mode == "local" and not _flag_was_passed(argv, "--constant_bottleneck"):
        args.constant_bottleneck = LOCAL_CONSTANT_BOTTLENECK
    _validate_task_outcome_consistency(args)
    return args


# Outcomes that imply a specific task_type / output_dim pairing.
_OUTCOME_TASK_EXPECTATIONS = {
    "status_h": {"task_type": "binary", "output_dim": 1},
    "discrete_time_1y": {"task_type": "binary", "output_dim": 1},
    "discrete_time_3y": {"task_type": "binary", "output_dim": 1},
    "discrete_time_5y": {"task_type": "binary", "output_dim": 1},
    "pathologic_stage_h": {"task_type": "multiclass", "output_dim": 4},
    # output_dim is cohort-specific; validated loosely below (multiclass >= 2).
    "molecular_subtype_h": {"task_type": "multiclass", "output_dim": None},
}


def _validate_task_outcome_consistency(args) -> None:
    """Refuse task/outcome combinations that would train the wrong head."""
    outcomes = list(getattr(args, "outcome", None) or [])
    if not outcomes:
        return
    primary = str(outcomes[0])
    expected = _OUTCOME_TASK_EXPECTATIONS.get(primary)
    task_type = str(getattr(args, "task_type", "binary"))
    output_dim = int(getattr(args, "output_dim", 1) or 1)

    if task_type == "survival":
        if output_dim != 1:
            raise ValueError(
                f"task_type=survival requires output_dim=1, got {output_dim}."
            )
        return

    if expected is None:
        if task_type == "multiclass" and output_dim < 2:
            raise ValueError(
                f"task_type=multiclass requires output_dim>=2, got {output_dim}."
            )
        if task_type == "binary" and output_dim != 1:
            raise ValueError(
                f"task_type=binary requires output_dim=1, got {output_dim}."
            )
        return

    exp_dim = expected.get("output_dim")
    if expected["task_type"] == "multiclass" and exp_dim is None:
        if task_type != "multiclass" or output_dim < 2:
            raise ValueError(
                f"Outcome {primary!r} requires task_type='multiclass' and "
                f"output_dim>=2 (cohort-specific), got task_type={task_type!r} "
                f"output_dim={output_dim}."
            )
        return

    if task_type != expected["task_type"] or output_dim != exp_dim:
        raise ValueError(
            f"Outcome {primary!r} requires task_type={expected['task_type']!r} "
            f"and output_dim={exp_dim}, but got "
            f"task_type={task_type!r} output_dim={output_dim}. "
            f"Example: -o {primary} --task_type {expected['task_type']} "
            f"--output_dim {exp_dim}"
        )
