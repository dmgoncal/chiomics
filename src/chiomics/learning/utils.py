import os
import torch
from torch.nn import Module
from typing import Dict, Any
import logging
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from chiomics.common.constants import (
    MODELS_DIR,
    FUSION_MAP,
    ACTIVATION_MAP,
    PERFORMANCE_STRATEGY,
    ensure_parent_dir,
)
from chiomics.common.distributed import unwrap_model, barrier
from chiomics.common.plots import plot_all_curves
from chiomics.common.utils import (
    save_embeddings,
    summarize_epoch_losses,
    summarize_per_omic_metric,
    normalize_result_keys,
)


logger = logging.getLogger(__name__)


# Early Stopping Class ------------------------------------------------------
class EarlyStopper:
    def __init__(self, patience=10, min_delta=1e-4, rel_delta=1e-4):
        """
        Args:
            patience (int): Number of epochs to wait
                after last significant improvement.
            min_delta (float): Absolute floor on the improvement required
                to reset the counter.
            rel_delta (float): Relative improvement required, as a fraction
                of ``|best_loss|``. The effective threshold is
                ``max(min_delta, rel_delta * |best_loss|)`` so the stopper
                stays well-behaved if the loss scale changes.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.rel_delta = rel_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.enabled = True

    def __call__(self, current_loss):
        if not getattr(self, "enabled", True):
            return False
        if self.best_loss is None:
            self.best_loss = current_loss
            self.counter = 0
            return self.early_stop

        scale = max(abs(self.best_loss), 1e-8)
        threshold = max(self.min_delta, self.rel_delta * scale)
        if current_loss < self.best_loss - threshold:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


# Clustering ------------------------------------------------------------------


def clustering(embeddings, labels):
    """Run KMeans clustering on embeddings and compute several cluster metrics.

    This function is defensive to NaNs in embeddings: NaNs are replaced with
    zeros with a warning to avoid scikit-learn failures.
    """
    # Defensive: ensure numpy array and handle NaNs
    import numpy as _np
    import warnings as _warnings
    embeddings = _np.asarray(embeddings, dtype=float)
    if _np.isnan(embeddings).any():
        _warnings.warn("Embeddings contain NaNs; replacing NaNs with 0.0 for clustering...")
        embeddings = _np.nan_to_num(embeddings, nan=0.0)

    n_clusters = len(set(labels))  # Or choose manually

    # Cap requested clusters to valid range for KMeans
    if n_clusters >= embeddings.shape[0] and embeddings.shape[0] > 1:
        _warnings.warn(f"Requested n_clusters ({n_clusters}) >= n_samples ({embeddings.shape[0]}); reducing to {embeddings.shape[0] - 1} for KMeans.")
        n_clusters = max(1, embeddings.shape[0] - 1)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    pred_clusters = kmeans.fit_predict(embeddings)

    # Number of distinct predicted clusters
    n_pred = len(_np.unique(pred_clusters))

    # Prepare placeholders
    silhouette = _np.nan
    calinski = _np.nan
    davies = _np.nan

    # Compute metrics only when valid
    if embeddings.shape[0] >= 2 and 2 <= n_pred <= (embeddings.shape[0] - 1):
        try:
            silhouette = silhouette_score(embeddings, pred_clusters)
        except Exception:
            silhouette = _np.nan
        try:
            calinski = calinski_harabasz_score(embeddings, pred_clusters)
        except Exception:
            calinski = _np.nan
        try:
            davies = davies_bouldin_score(embeddings, pred_clusters)
        except Exception:
            davies = _np.nan
    else:
        _warnings.warn(f"Degenerate clustering: n_pred_clusters={n_pred}, n_samples={embeddings.shape[0]}; some metrics will be NaN.")

    # ARI and NMI are safe to compute (will return 0.0 for trivial cases)
    try:
        ari = adjusted_rand_score(labels, pred_clusters)
    except Exception:
        ari = _np.nan
    try:
        nmi = normalized_mutual_info_score(labels, pred_clusters)
    except Exception:
        nmi = _np.nan

    return {"silhouette": silhouette, "calinski": calinski,
            "davies": davies, "ari": ari, "nmi": nmi}


# Model Serialization ---------------------------------------------------------


def _checkpoint_stem(config: Dict[str, Any]) -> str:
    """Short, filesystem-safe checkpoint stem: a readable prefix plus a hash of the config."""
    import hashlib

    def format_value(v):
        if isinstance(v, list):
            return "x".join(str(i) for i in v)
        return v

    def format_kv(k, v):
        v = format_value(v)
        if k == "fuser":
            return f"{k}-{v.__class__.__name__}"
        if k == "activation":
            return f"{k}-{getattr(v, '__name__', type(v).__name__)}"
        return f"{k}-{v}"

    descriptive = "__".join(format_kv(k, config[k]) for k in config)
    digest = hashlib.sha1(descriptive.encode("utf-8")).hexdigest()[:12]
    fuser = config.get("fuser")
    fuser_name = (
        fuser.__class__.__name__ if fuser is not None else "nofuser"
    )
    task = config.get("task_type", "task")
    latent = config.get("latent_dim", "L")
    # Keep basename well under 255 chars even with "_preprocessors.joblib".
    return f"{fuser_name}_{task}_L{latent}_{digest}"


def should_serialize_checkpoint(serialize: bool, cv_splits: int) -> bool:
    """Return whether a fold should write a ``.pth`` (single-split only)."""
    return bool(serialize) and int(cv_splits) == 1


def save_model(
    model: Module,
    config: Dict[str, Any],
    preprocessors=None,
    *,
    stem: str | None = None,
    class_names=None,
) -> str:
    """Saves model state_dict and config. Returns the checkpoint path.

    ``class_names`` (ordered training label set) is persisted so evaluation
    loaders can align one-hot / category codes without silently renumbering.
    """
    import joblib

    model = unwrap_model(model)
    file_name = stem.strip() if stem else _checkpoint_stem(config)
    if not file_name:
        raise ValueError("checkpoint stem must be a non-empty string")
    file_path = os.path.join(MODELS_DIR, file_name + ".pth")
    ensure_parent_dir(file_path)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": config,
    }
    if class_names is not None:
        checkpoint["class_names"] = list(class_names)
    torch.save(checkpoint, file_path)
    if preprocessors is not None:
        prep_path = file_path.replace(".pth", "_preprocessors.joblib")
        joblib.dump(preprocessors, prep_path)
    return file_path


def load_preprocessors(checkpoint_path: str):
    """Load fitted preprocessor dict saved alongside a model checkpoint."""
    import joblib

    prep_path = checkpoint_path.replace(".pth", "_preprocessors.joblib")
    if not os.path.isfile(prep_path):
        raise FileNotFoundError(f"No preprocessor artifact at {prep_path}")
    return joblib.load(prep_path)


def load_model(model_class: type, file_path: str) -> Module:
    """Loads a model from checkpoint including its config."""
    checkpoint = torch.load(file_path, map_location='cpu', weights_only=False)
    config = checkpoint['model_config']
    model = model_class(**config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def is_scalar(v):
    return isinstance(v, (int, float)) or (
        torch.is_tensor(v) and v.ndim == 0
    )


def format_metrics(metrics, prefix="", fmt=".3f"):
    return {
        f"{prefix}{k}": f"{float(v):{fmt}}"
        for k, v in metrics.items()
        if is_scalar(v) and float(v) > 0
    }


def create_fold_model(args, input_dims, inferred_output_dim, device, runtime):
    """Create and wrap model for a fold."""
    from chiomics.learning.models import XVAEClassifierWrapper

    fuser_instance = FUSION_MAP[args.fusion_type](
        **args.fusion_kwargs,
        latents_n=len(args.layers),
        latent_dim=args.latent,
        modalities=args.layers,
        dropout=args.dropout,
    )

    model_kwargs = {
        "input_dims_list": input_dims,
        "latent_dim": args.latent,
        "reduction": args.reduction,
        "variational": args.variational,
        "denoising": args.denoising,
        "dropout_prob": args.dropout,
        "layer_dropout": args.layer_dropout,
        "latent_dropout": args.latent_dropout,
        "fuser": fuser_instance,
        "activation": ACTIVATION_MAP[args.activation],
        "constant_bottleneck": args.constant_bottleneck,
        "task_type": args.task_type,
        "output_dim": args.output_dim,
        "asymmetry_factor": args.asymmetry_factor,
        "expose_modality_presence": args.expose_modality_presence,
        "apply_latent_modality_mask": bool(
            getattr(args, "apply_latent_modality_mask", True)
        ),
        "head_type": str(getattr(args, "head_type", "linear") or "linear"),
        "head_init_seed": getattr(args, "head_init_seed", None),
    }

    if args.classification and args.task_type == "multiclass":
        if args.output_dim != inferred_output_dim and runtime.is_main_process:
            logger.warning(
                "Overriding output_dim=%s with inferred class count=%s "
                "from fold training labels.",
                args.output_dim,
                inferred_output_dim,
            )
        model_kwargs["output_dim"] = inferred_output_dim

    model = XVAEClassifierWrapper(**model_kwargs)

    if runtime.parallelism == "ddp":
        if not args.ddp_find_unused_parameters:
            logger.warning(
                "DDP is running with find_unused_parameters=False. "
                "This can hang when some ranks see batches without labels and skip classification gradients."
            )
        model = model.to(device)
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[runtime.local_rank] if device.type == "cuda" else None,
            output_device=runtime.local_rank if device.type == "cuda" else None,
            find_unused_parameters=args.ddp_find_unused_parameters,
        )
    elif runtime.parallelism == "data_parallel":
        model = torch.nn.DataParallel(model)
        model = model.to(device)
    else:
        model = model.to(device)

    return model, model_kwargs


def set_requires_grad(module: Module, enabled: bool) -> None:
    """Enable or disable gradients for all parameters in ``module``."""
    for param in module.parameters():
        param.requires_grad = bool(enabled)


def set_random_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNGs for reproducibility."""
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Deterministic cuDNN
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # PyTorch deterministic algorithms (recommended)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _global_modality_weight_params(model):
    """Return ``LearnedWeightedFusion.logits`` when present (else empty).

    These global scalars start at zero (= uniform / ``avg``) and need a much
    higher LR than the encoder backbone to leave the uniform basin before
    early stopping. Soft-attention / transformer fusion params are *not*
    included — they share the backbone schedule by design.
    """
    fuser = getattr(getattr(model, "xvae", None), "fuser", None)
    logits = getattr(fuser, "logits", None) if fuser is not None else None
    if isinstance(logits, torch.nn.Parameter) and logits.requires_grad:
        return [logits]
    return []


def setup_fold_optimizers(model, args):
    """Create optimizer, scheduler, and early stopper for a fold."""
    opt_name = str(getattr(args, "optimizer", "adam") or "adam").lower()
    opt_cls = torch.optim.AdamW if opt_name == "adamw" else torch.optim.Adam
    base_lr = float(args.learning_rate)
    base_wd = float(args.weight_decay)
    fusion_lr = getattr(args, "fusion_learning_rate", None)
    fusion_wd = getattr(args, "fusion_weight_decay", None)

    weight_params = _global_modality_weight_params(model)
    if fusion_lr is not None and weight_params:
        weight_ids = {id(p) for p in weight_params}
        other = [p for p in model.parameters() if p.requires_grad and id(p) not in weight_ids]
        wd_weights = float(base_wd if fusion_wd is None else fusion_wd)
        param_groups = [
            {"params": other, "lr": base_lr, "weight_decay": base_wd},
            {
                "params": weight_params,
                "lr": float(fusion_lr),
                "weight_decay": wd_weights,
            },
        ]
        optimizer = opt_cls(param_groups)
    else:
        optimizer = opt_cls(
            model.parameters(),
            lr=base_lr,
            weight_decay=base_wd,
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_scheduler_factor,
        patience=args.lr_scheduler_patience,
        threshold=args.lr_scheduler_threshold,
        min_lr=args.lr_scheduler_min_lr,
    )
    early_stop_metric = str(getattr(args, "early_stop_metric", "selection_total") or "selection_total")
    if early_stop_metric == "none":
        # Patience that never fires; train_model also skips calling it.
        early_stopper = EarlyStopper(patience=10**9)
        early_stopper.enabled = False
    else:
        early_stopper = EarlyStopper(patience=args.early_stop_patience)
        early_stopper.enabled = True
    return optimizer, scheduler, early_stopper


def resolve_split_and_model_seeds(args, fold_idx: int) -> tuple:
    """Return ``(split_seed, model_seed)`` for a fold.

    With ``args.split_seed``, splits follow it and ``args.seed`` only sets the
    initialisation; otherwise ``split_seed = seed`` and ``model_seed = seed + fold_idx``.
    """
    explicit_split = getattr(args, "split_seed", None)
    if explicit_split is not None:
        return int(explicit_split), int(args.seed)
    return int(args.seed), int(args.seed) + int(fold_idx)


def run_single_fold(runtime, data_aligned, args, fold_idx, device, unique_run_id, cv_splits, epoch_callback=None):
    """Train, select and evaluate one fold; return its result dict.

    Without ``epoch_callback``, ``args.selection_metric`` (``val_f1`` or ``val_cls``)
    installs a :class:`~chiomics.learning.selection.SelectionCallback`, whose best
    weights are restored before evaluation. Runs without a task loss never select
    on labels.
    """
    from chiomics.data.utils import make_dataloaders
    from chiomics.learning.train import train_model
    from chiomics.learning.evaluate import evaluate_model, evaluate_model_head
    from chiomics.learning.selection import (
        make_val_cls_selection_callback,
        make_val_f1_selection_callback,
    )

    split_seed, model_seed = resolve_split_and_model_seeds(args, fold_idx)
    fold_name = f"fold{fold_idx + 1}"
    fold_run_id = f"{unique_run_id}_{fold_name}" if cv_splits > 1 else unique_run_id

    selection_metric = getattr(args, "selection_metric", "val_f1")
    cls_weight = float(getattr(args, "cls_loss_weight", 1.0) or 0.0)
    unsupervised = (not getattr(args, "classification", False)) or cls_weight <= 0.0
    early_stop_metric = str(
        getattr(args, "early_stop_metric", "selection_total") or "selection_total"
    )
    if unsupervised:
        # Leakage guard: never stop/select on labels when the task head is off.
        early_stop_metric = "val_recon"
        if selection_metric in ("val_f1", "val_cls"):
            selection_metric = "composite_loss"

    auto_selection_callback = False
    if (
        epoch_callback is None
        and not unsupervised
        and getattr(args, "classification", False)
        and getattr(args, "task_type", "") in ("binary", "multiclass", "survival")
    ):
        if selection_metric == "val_f1":
            epoch_callback = make_val_f1_selection_callback(
                getattr(args, "task_type", "binary")
            )
        elif selection_metric == "val_cls":
            epoch_callback = make_val_cls_selection_callback()
        auto_selection_callback = epoch_callback is not None
        if epoch_callback is not None and runtime.is_main_process:
            logger.info(
                "Using %s SelectionCallback for fold %s (task_type=%s).",
                selection_metric,
                fold_idx + 1,
                getattr(args, "task_type", "binary"),
            )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    if runtime.is_main_process:
        logger.info(
            "Starting %s/%s (split_seed=%s, model_seed=%s)",
            fold_idx + 1,
            cv_splits,
            split_seed,
            model_seed,
        )

    (
        train_loader,
        val_loader,
        test_loader,
        all_loader,
        probe_train_loader,
        full_val_loader,
        fitted_preprocessors,
    ) = make_dataloaders(
        data_aligned,
        batch_size=args.batch_size,
        seed=split_seed,
        model_seed=model_seed,
        cv_splits=cv_splits if getattr(args, "split_mode", "standard") != "loco" else 1,
        cv_fold=fold_idx,
        val_ratio=args.cv_val_ratio,
        num_workers=getattr(args, "num_workers", 0),
        distributed=runtime.is_distributed,
        rank=runtime.rank,
        world_size=runtime.world_size,
        split_mode=getattr(args, "split_mode", "standard"),
        loco_cohort=getattr(args, "loco_cohort", None),
        max_features_per_omic=int(getattr(args, "max_features_per_omic", 0) or 0),
        train_subsample_frac=float(getattr(args, "train_subsample_frac", 1.0) or 1.0),
    )
    val_loader_for_metrics = full_val_loader if full_val_loader is not None else val_loader

    underlying_dataset = (
        train_loader.dataset.dataset
        if hasattr(train_loader.dataset, "dataset")
        else train_loader.dataset
    )
    input_dims = [x.shape[1] for x in underlying_dataset.omics_tensors]
    inferred_output_dim = int(underlying_dataset.y_oh.shape[1])

    set_random_seed(model_seed)
    model = None
    optimizer = None
    scheduler = None
    early_stopper = None
    train_losses = None
    val_losses = None
    fold_result_to_return = None

    try:
        model, model_kwargs = create_fold_model(args, input_dims, inferred_output_dim, device, runtime)
        optimizer, scheduler, early_stopper = setup_fold_optimizers(model, args)

        div_warmup_end = int(getattr(args, "divergence_warmup_start", 0) or 0) + int(
            getattr(args, "divergence_warmup_epochs", 0) or 0
        )
        early_stop_warmup_epochs = max(
            int(getattr(args, "early_stop_warmup_epochs", 0) or 0),
            div_warmup_end,
        )
        if auto_selection_callback and getattr(args, "selection_respect_warmup", False):
            epoch_callback.min_epoch = int(early_stop_warmup_epochs)

        from chiomics.data.utils import compute_mutation_class_stats, is_mutation_omic

        mutation_pos_weight = None
        mutation_focal_alpha = float(getattr(args, "mutation_focal_alpha", -1.0))
        if any(is_mutation_omic(name) for name in args.layers):
            mut_stats = compute_mutation_class_stats(train_loader, args.layers)
            mutation_pos_weight = float(mut_stats["pos_weight"])
            # Sentinel < 0 => prevalence-matched positive-class alpha (1 - prevalence).
            if mutation_focal_alpha < 0.0:
                mutation_focal_alpha = float(mut_stats["focal_alpha"])
            if runtime.is_main_process:
                logger.info(
                    "Mutation class balance (train fold): n_pos=%.0f n_neg=%.0f "
                    "pos_weight=%.4f focal_alpha=%.4f (strategy=%s)",
                    mut_stats["n_pos"],
                    mut_stats["n_neg"],
                    mutation_pos_weight,
                    mutation_focal_alpha,
                    getattr(args, "mutation_recon_loss", "weighted_bce"),
                )

        train_losses, val_losses, best_epoch, best_val_selection_total = train_model(
            model,
            train_loader,
            val_loader,
            args.epochs,
            device,
            args.variational,
            args.classification,
            optimizer,
            scheduler,
            early_stopper,
            task_type=args.task_type,
            early_stop_warmup_epochs=early_stop_warmup_epochs,
            early_stop_metric=early_stop_metric,
            divergence_target_weight=args.divergence_target_weight,
            divergence_warmup_start=args.divergence_warmup_start,
            divergence_warmup_epochs=args.divergence_warmup_epochs,
            divergence_schedule_type=args.divergence_schedule_type,
            kl_free_bits=args.kl_free_bits,
            recon_loss_weight=args.recon_loss_weight,
            recon_loss_type=args.recon_loss_type,
            cls_loss_weight=args.cls_loss_weight,
            contrastive_loss_weight=args.contrastive_loss_weight,
            cls_warmup_start=args.cls_warmup_start,
            cls_warmup_epochs=args.cls_warmup_epochs,
            divergence_mode=args.divergence_mode,
            kl_normalization=getattr(args, "kl_normalization", "per_feature"),
            clip_grad_norm=getattr(args, "clip_grad_norm", 1.0),
            use_amp=getattr(args, "use_amp", True),
            epoch_callback=epoch_callback,
            scheduler_warmup_epochs=(
                int(early_stop_warmup_epochs)
                if getattr(args, "scheduler_respect_warmup", False)
                else 0
            ),
            metric_val_loader=val_loader_for_metrics,
            omic_types=list(args.layers),
            mutation_recon_loss=getattr(args, "mutation_recon_loss", "focal"),
            mutation_pos_weight=mutation_pos_weight,
            mutation_focal_gamma=float(getattr(args, "mutation_focal_gamma", 2.0)),
            mutation_focal_alpha=mutation_focal_alpha,
        )

        # Evaluate the checkpoint chosen by the selection callback.
        if epoch_callback is not None and getattr(epoch_callback, "best_state_dict", None) is not None:
            model.load_state_dict(epoch_callback.best_state_dict)
            logger.info(
                "Restored selection-callback best state (value=%.5f, epoch=%s) for fold evaluation.",
                getattr(epoch_callback, "best_value", float("nan")),
                getattr(epoch_callback, "best_epoch", -1),
            )

        epochs_ran = len(train_losses.get("total", []))
        stopped_early = int(epochs_ran < int(args.epochs))

        if runtime.is_distributed:
            barrier()

        def _at_best_epoch(series: list, best_ep) -> float:
            """Read a value from an epoch log at the best epoch (1-based index)."""
            try:
                idx = int(best_ep) - 1
                if 0 <= idx < len(series):
                    return float(series[idx])
            except (TypeError, ValueError):
                pass
            return float("nan")

        if runtime.is_main_process:
            if args.plot_training_curves:
                plot_all_curves(train_losses, "train", fold_run_id)
                plot_all_curves(val_losses, "val", fold_run_id)

            fold_result = {
                "fold": fold_idx + 1,
                "split_seed": int(split_seed),
                "model_seed": int(model_seed),
                "early_stop_metric": early_stop_metric,
                "epochs_ran": epochs_ran,
                "stopped_early": stopped_early,
                "best_epoch": best_epoch,
                "best_val_selection_total": best_val_selection_total,
                "selection_metric": selection_metric,
                "selection_best_value": float(
                    getattr(epoch_callback, "best_value", float("nan"))
                )
                if epoch_callback is not None
                else float("nan"),
                "selection_best_epoch": int(
                    getattr(epoch_callback, "best_epoch", -1)
                )
                if epoch_callback is not None
                else -1,
                "output_dim_effective": model_kwargs["output_dim"],
                "train_total": summarize_epoch_losses(train_losses["total"], PERFORMANCE_STRATEGY),
                "train_selection_total": summarize_epoch_losses(
                    train_losses["selection_total"], PERFORMANCE_STRATEGY
                ),
                "train_recon": summarize_epoch_losses(train_losses["recon"], PERFORMANCE_STRATEGY),
                "train_kl": summarize_epoch_losses(train_losses["kl"], PERFORMANCE_STRATEGY),
                "train_cls": summarize_epoch_losses(train_losses["cls"], PERFORMANCE_STRATEGY),
                "train_contrastive": summarize_epoch_losses(
                    train_losses.get("contrastive", []), PERFORMANCE_STRATEGY
                ),
                "val_total": summarize_epoch_losses(val_losses["total"], PERFORMANCE_STRATEGY),
                "val_selection_total": summarize_epoch_losses(
                    val_losses["selection_total"], PERFORMANCE_STRATEGY
                ),
                "val_recon": summarize_epoch_losses(val_losses["recon"], PERFORMANCE_STRATEGY),
                # val_kl is 0 whenever the KL weight starts at 0; use the *_final variants.
                "val_kl": summarize_epoch_losses(val_losses["kl"], PERFORMANCE_STRATEGY),
                "val_cls": summarize_epoch_losses(val_losses["cls"], PERFORMANCE_STRATEGY),
                "val_contrastive": summarize_epoch_losses(
                    val_losses.get("contrastive", []), PERFORMANCE_STRATEGY
                ),
                # KL diagnostics: last epoch.
                "val_kl_final": summarize_epoch_losses(val_losses.get("kl", []), 'final'),
                "val_kl_effective_final": summarize_epoch_losses(
                    val_losses.get("kl_effective", []), 'final'
                ),
                "val_kl_effective_best_epoch": _at_best_epoch(
                    val_losses.get("kl_effective", []), best_epoch
                ),
                "val_kl_unclamped_final": summarize_epoch_losses(
                    val_losses.get("kl_unclamped", []), 'final'
                ),
                "val_kl_unclamped_best_epoch": _at_best_epoch(
                    val_losses.get("kl_unclamped", []), best_epoch
                ),
                "train_kl_unclamped_final": summarize_epoch_losses(
                    train_losses.get("kl_unclamped", []), 'final'
                ),
            }

            for metric_name in ("recon", "kl", "mmd"):
                fold_result.update(
                    summarize_per_omic_metric(
                        train_losses,
                        val_losses,
                        args.layers,
                        metric_name,
                        PERFORMANCE_STRATEGY,
                    )
                )

            # Per-omic KL diagnostics: last epoch.
            for metric_name in (
                "kl_unclamped",
                "kl_active_units",
                "kl_frac_active",
                "kl_frac_live",
                "kl_posterior_abs_mean",
                "kl_posterior_var",
            ):
                fold_result.update(
                    summarize_per_omic_metric(
                        train_losses,
                        val_losses,
                        args.layers,
                        metric_name,
                        'final',
                    )
                )

            # Validation head metrics on the (restored best) model. These are the
            # leakage-free selection targets for the supervised search stages
            # (val_head_f1 = positive-class / binary F1 for binary tasks, or
            # macro-F1 for multiclass). Test-set evaluation below is only used
            # for final reporting, never for hyperparameter selection.
            if args.classification and args.task_type in ("multiclass", "binary", "survival"):
                try:
                    val_head = evaluate_model_head(
                        model,
                        val_loader_for_metrics,
                        device,
                        task_type=args.task_type,
                    )
                    fold_result["val_head_accuracy"] = float(val_head.get("head_accuracy", float("nan")))
                    fold_result["val_head_auc"] = float(val_head.get("head_auc", float("nan")))
                    fold_result["val_head_f1"] = float(val_head.get("head_f1", float("nan")))
                    if "head_cindex" in val_head:
                        fold_result["val_head_cindex"] = float(val_head["head_cindex"])
                except Exception:
                    logger.exception("Validation head evaluation failed for %s.", fold_run_id)

                # Per-cohort head metrics on the same validation predictions. Pooled
                # metrics alone cannot tell a genuinely transferable model from one
                # that has learned cohort prevalence, so any analysis contrasting
                # pooled against within-cohort performance needs these.
                if args.task_type in ("multiclass", "binary"):
                    try:
                        from chiomics.learning.evaluate import (
                            evaluate_model_head_per_cohort,
                        )

                        per_cohort = evaluate_model_head_per_cohort(
                            model, val_loader_for_metrics, device
                        )
                        fold_result["val_head_per_cohort"] = per_cohort.get(
                            "per_cohort", {}
                        )
                    except Exception:
                        logger.exception(
                            "Per-cohort head evaluation failed for %s.", fold_run_id
                        )

            # Per-dimension KL diagnostics (percentiles + multi-threshold active frac).
            fold_result.update(
                _summarize_kl_per_dim_diagnostics(val_losses, args.layers)
            )

            if args.run_post_eval:
                results = evaluate_model(
                    model,
                    test_loader,
                    fold_run_id,
                    device=device,
                    projects=args.projects,
                    evaluate_head=args.evaluate_head,
                    evaluate_probes=args.evaluate_probes,
                    evaluate_clinical_probes=args.evaluate_clinical_probes,
                    run_missing_modality_robustness=getattr(
                        args, "evaluate_missing_modality_robustness", False
                    ),
                    probe_train_loader=probe_train_loader,
                    umap_mode=args.umap_mode,
                    all_loader=all_loader,
                    task_type=args.task_type,
                    evaluate_mlp_probe=bool(getattr(args, "evaluate_mlp_probe", False)),
                    evaluate_modality_probes=bool(
                        getattr(args, "evaluate_modality_probes", False)
                    ),
                )

                robustness = results.pop("missing_modality_robustness", None)
                if robustness and isinstance(robustness, dict) and "scenarios" in robustness:
                    # Kept on the fold result even if the CSV cannot be written.
                    fold_result["missing_modality_robustness"] = robustness
                    try:
                        from chiomics.common.utils import save_results

                        for scenario_name, scenario_metrics in robustness["scenarios"].items():
                            row = {
                                "run_id": fold_run_id,
                                "scenario": scenario_name,
                                "ablated": ",".join(scenario_metrics.get("ablated", [])),
                                "subset": scenario_metrics.get("subset", "all"),
                                "n_samples": scenario_metrics.get("n_samples"),
                                "n_positive": scenario_metrics.get("n_positive"),
                                "prevalence": scenario_metrics.get("prevalence"),
                                "head_accuracy": scenario_metrics.get("head_accuracy"),
                                "head_auc": scenario_metrics.get("head_auc"),
                                "head_ap": scenario_metrics.get("head_ap"),
                                "head_f1": scenario_metrics.get("head_f1"),
                                "fusion_type": args.fusion_type,
                                "outcome": args.outcome[0] if args.outcome else "",
                            }
                            save_results(
                                row,
                                "missing_modality_robustness.csv",
                                drop_duplicates_subset=["run_id", "scenario", "subset"],
                                overwrite=True,
                            )
                    except OSError as exc:
                        logger.warning(
                            "Could not persist missing_modality_robustness.csv "
                            "(%s); metrics remain on the fold result.",
                            exc,
                        )

                if args.run_explainability:
                    from chiomics.learning.explainability import explain_model
                    explain_out = explain_model(
                        model, test_loader, data_aligned, device=device, run_id=fold_run_id
                    )
                    # Save the global IG ranking; the array also stays on the fold result.
                    if isinstance(explain_out, dict):
                        ig_global = explain_out.get("ig_global_attribution")
                        if isinstance(ig_global, np.ndarray) and ig_global.size:
                            try:
                                ig_path = save_embeddings(
                                    ig_global,
                                    f"{fold_run_id}_ig_global",
                                    file_format="npy",
                                )
                                fold_result["ig_global_attribution_path"] = ig_path
                            except OSError as exc:
                                logger.warning(
                                    "Could not persist IG attributions for %s (%s).",
                                    fold_run_id,
                                    exc,
                                )
                            fold_result["ig_global_attribution"] = ig_global
                            fold_result["ig_n_features"] = float(ig_global.size)
                            ig_random = explain_out.get(
                                "ig_global_attribution_random"
                            )
                            if (
                                isinstance(ig_random, np.ndarray)
                                and ig_random.size
                            ):
                                try:
                                    ig_rand_path = save_embeddings(
                                        ig_random,
                                        f"{fold_run_id}_ig_global_random",
                                        file_format="npy",
                                    )
                                    fold_result[
                                        "ig_global_attribution_random_path"
                                    ] = ig_rand_path
                                except OSError as exc:
                                    logger.warning(
                                        "Could not persist random IG for %s (%s).",
                                        fold_run_id,
                                        exc,
                                    )
                                fold_result[
                                    "ig_global_attribution_random"
                                ] = ig_random
                        else:
                            results["explainability_status"] = "empty_attribution"
                    else:
                        results["explainability_status"] = "skipped"
                else:
                    results["explainability_status"] = "disabled"

                embeddings_array = results.pop("embeddings", None)
                # ``latents_path`` supersedes the per-run test-only dump.
                if embeddings_array is not None and not getattr(args, "latents_path", None):
                    embedding_path = save_embeddings(embeddings_array, fold_run_id, file_format="npy")
                    fold_result[f"embeddings_path_{fold_name}"] = embedding_path

                fold_result.update(normalize_result_keys(results))
            else:
                fold_result["post_eval_status"] = "disabled"

            if getattr(args, "latents_path", None):
                from chiomics.learning.evaluate import save_latents

                fold_result["latents_path"] = save_latents(
                    model,
                    {
                        "fit": probe_train_loader,
                        "val": val_loader_for_metrics,
                        "test": test_loader,
                    },
                    device,
                    args.latents_path,
                )

            if should_serialize_checkpoint(args.serialize, cv_splits):
                ckpt_path = save_model(
                    model,
                    model_kwargs,
                    preprocessors=fitted_preprocessors,
                    stem=getattr(args, "checkpoint_stem", None),
                    class_names=getattr(underlying_dataset, "class_names", None),
                )
                fold_result["checkpoint_path"] = ckpt_path

            fold_result_to_return = fold_result
    except torch.cuda.OutOfMemoryError:
        logger.warning("CUDA OOM during %s", fold_run_id)
        raise
    finally:
        del model, optimizer, scheduler, early_stopper, train_losses, val_losses
        del train_loader, val_loader, test_loader, all_loader, probe_train_loader, full_val_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Wait for rank 0 to finish evaluation before the next fold.
    if runtime.is_distributed:
        barrier()

    return fold_result_to_return


def run_cv_training(runtime, data_aligned, args, device, unique_run_id, cv_splits, epoch_callback=None):
    """Execute all cross-validation folds and collect main-process fold results.

    An explicit ``epoch_callback`` is only forwarded when ``cv_splits == 1``.
    Checkpoint selection is installed per fold by ``run_single_fold`` from
    ``args.selection_metric``.
    """
    fold_results = []
    for fold_idx in range(cv_splits):
        fold_cb = epoch_callback if cv_splits == 1 else None
        fold_result = run_single_fold(
            runtime, data_aligned, args, fold_idx, device, unique_run_id, cv_splits,
            epoch_callback=fold_cb,
        )
        if fold_result is not None:
            fold_results.append(fold_result)
    return fold_results


def _summarize_kl_per_dim_diagnostics(val_losses, layers) -> Dict[str, float]:
    """Derive KL-per-dim percentiles and multi-threshold active fractions.

    Uses the final-epoch ``ind_kl_per_dim`` vector (one value per latent dim per omic).
    """
    from chiomics.learning.train import (
        ACTIVE_KL_THRESHOLD,
        ACTIVE_KL_SWEEP_THRESHOLDS,
        frac_active_at_threshold,
        kl_per_dim_percentiles,
    )

    results: Dict[str, float] = {}
    per_epoch = val_losses.get("ind_kl_per_dim", [])
    if not per_epoch:
        return results
    final_epoch = per_epoch[-1]
    if not isinstance(final_epoch, (list, tuple)):
        return results

    for idx, omic in enumerate(layers):
        if idx >= len(final_epoch):
            continue
        vec = final_epoch[idx]
        try:
            arr = np.asarray(vec, dtype=float)
        except Exception:
            continue
        if arr.ndim != 1 or arr.size == 0:
            continue
        pct = kl_per_dim_percentiles(arr)
        for name, value in pct.items():
            results[f"val_kl_per_dim_{name}_{omic}"] = float(value)
        for thr in ACTIVE_KL_SWEEP_THRESHOLDS:
            results[f"val_kl_frac_active_at_{thr}_{omic}"] = frac_active_at_threshold(
                arr, thr
            )
        results[f"val_kl_frac_active_default_{omic}"] = frac_active_at_threshold(
            arr, ACTIVE_KL_THRESHOLD
        )
    return results
