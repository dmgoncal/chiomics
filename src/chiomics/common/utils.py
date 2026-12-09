import os
from typing import Dict, List, Any, Union
import pandas as pd
import argparse
import numbers
import traceback
from chiomics.common.constants import RESULTS_DIR, EMBEDDINGS_DIR, ensure_parent_dir
import numpy as np


def save_embeddings(
    embeddings: np.ndarray,
    run_id: str,
    file_format: str = 'npy'
) -> str:
    """
    Save latent embeddings to disk.
    
    Args:
        embeddings: (n_samples, latent_dim) numpy array of latent vectors
        run_id: Unique run identifier (used as filename)
        file_format: 'npy' (default, fast), 'npz', or 'h5' (requires h5py)
    
    Returns:
        Path to saved embeddings file
    """
    if file_format == 'npy':
        file_path = os.path.join(EMBEDDINGS_DIR, f"{run_id}.npy")
        ensure_parent_dir(file_path)
        np.save(file_path, embeddings)
    elif file_format == 'npz':
        file_path = os.path.join(EMBEDDINGS_DIR, f"{run_id}.npz")
        ensure_parent_dir(file_path)
        np.savez_compressed(file_path, embeddings=embeddings)
    else:
        raise ValueError(f"Unsupported file format: {file_format}. Use 'npy' or 'npz'.")

    return file_path


def save_results(
    results: Dict[str, Any],
    file_name: str,
    drop_duplicates_subset: List[str],
    overwrite=False
) -> None:
    """
    Save row of results in existing dataframe or creates a new one.
    
    Args:
        results: Dictionary containing result data to save
        file_name: Name of the CSV file (with or without .csv extension)
        drop_duplicates_subset: Column names to use for identifying duplicates.
                               Last occurrence is kept.
    
    Raises:
        ValueError: If drop_duplicates_subset contains keys not in results
    """
    # Ensure .csv extension
    if not file_name.endswith('.csv'):
        file_name += '.csv'

    # Validate that subset columns exist in results
    missing_keys = set(drop_duplicates_subset) - set(results.keys())
    if missing_keys:
        raise ValueError(
            f"Columns {missing_keys} specified in drop_duplicates_subset "
            f"are not present in results keys: {list(results.keys())}"
        )

    file_path = os.path.join(RESULTS_DIR, file_name)
    ensure_parent_dir(file_path)

    # Load existing results or create new dataframe
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        df = pd.DataFrame()

    # Align columns in one shot (avoids fragmented frame.insert warnings).
    needed_cols = list(dict.fromkeys([*df.columns, *results.keys(), *drop_duplicates_subset]))
    df = df.reindex(columns=needed_cols)
    new_row = pd.DataFrame([results]).reindex(columns=needed_cols)
    df = pd.concat([df, new_row], ignore_index=True)

    df[drop_duplicates_subset] = df[drop_duplicates_subset].astype(str)

    # Remove duplicate results, keeping the last occurrence
    if overwrite:
        df = df.drop_duplicates(subset=drop_duplicates_subset, keep="last")

    # Save to file
    df.to_csv(file_path, index=False)


def str2bool(v: Union[str, bool]) -> bool:
    """
    Convert string representation of boolean to actual boolean value.
    Useful for argparse arguments.
    
    Args:
        v: String or boolean value to convert
        
    Returns:
        Boolean value
        
    Raises:
        argparse.ArgumentTypeError: If string cannot be interpreted as boolean
        
    Examples:
        >>> str2bool('yes')
        True
        >>> str2bool('no')
        False
        >>> str2bool(True)
        True
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(
            f"Boolean value expected. Got '{v}'. "
            f"Valid values: yes/true/t/y/1 or no/false/f/n/0"
        )


def summarize_epoch_losses(loss_list: List[float], strategy: str = 'final') -> float:
    """
    Summarize a list of per-epoch losses according to a strategy.

    Args:
        loss_list: List of floats (losses per epoch)
        strategy: 'final' | 'min' | 'mean'

    Returns:
        A single float summarizing the list
    """
    if not loss_list:
        return float('nan')

    strategy = strategy.lower()
    if strategy == 'final':
        return loss_list[-1]
    elif strategy == 'min':
        return min(loss_list)
    elif strategy == 'mean':
        return float(np.mean(loss_list))
    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Use 'final', 'min' or 'mean'.")


def summarize_per_omic_metric(
    train_losses: Dict[str, Any],
    val_losses: Dict[str, Any],
    layers: List[str],
    metric_name: str,
    strategy: str = 'final',
) -> Dict[str, float]:
    """
    Summarize a per-omic metric tracked across epochs for train/val logs.

    Expected log structure for each metric is a key named ``ind_<metric_name>``
    containing a list of per-epoch lists, where each inner list is ordered by
    ``layers`` and stores one value per omic.

    Args:
        train_losses: Training log dictionary.
        val_losses: Validation log dictionary.
        layers: Ordered list of omic names.
        metric_name: Base metric name (e.g. ``recon``, ``kl``, ``mmd``).
        strategy: Summary strategy passed to ``summarize_epoch_losses``.

    Returns:
        Dict with keys:
            ``train_<metric_name>_<omic>`` and ``val_<metric_name>_<omic>``
            for each omic in ``layers``.
    """
    metric_results = {}
    source_key = f"ind_{metric_name}"

    for idx, omic_name in enumerate(layers):
        train_series = [
            epoch_losses[idx]
            for epoch_losses in train_losses.get(source_key, [])
            if len(epoch_losses) > idx
        ]
        val_series = [
            epoch_losses[idx]
            for epoch_losses in val_losses.get(source_key, [])
            if len(epoch_losses) > idx
        ]

        metric_results[f"train_{metric_name}_{omic_name}"] = (
            summarize_epoch_losses(train_series, strategy)
        )
        metric_results[f"val_{metric_name}_{omic_name}"] = (
            summarize_epoch_losses(val_series, strategy)
        )

    return metric_results


def is_numeric_metric(value: Any) -> bool:
    return isinstance(value, numbers.Number) and not isinstance(value, bool)


def normalize_result_key(key: str) -> str:
    if key == "clinical_probe_metrics":
        return "test_clinical_probe_metrics"
    if key in {"ari", "nmi", "silhouette", "calinski", "davies"}:
        return f"test_{key}"
    if key.startswith("head_") or key.startswith("probe_"):
        return f"test_{key}"
    return key


def normalize_result_keys(results: Dict[str, Any]) -> Dict[str, Any]:
    return {normalize_result_key(key): value for key, value in results.items()}


def aggregate_fold_metrics(fold_results: List[Dict[str, Any]]) -> Dict[str, float]:
    aggregated: Dict[str, float] = {}
    if not fold_results:
        return aggregated

    metric_keys = set().union(*(result.keys() for result in fold_results))
    for key in sorted(metric_keys):
        if key == "fold":
            continue
        values = [
            result[key]
            for result in fold_results
            if key in result and is_numeric_metric(result[key])
        ]
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        aggregated[f"{key}_mean"] = mean_val
        aggregated[f"{key}_std"] = std_val

    return aggregated


def build_run_specs(args: Any, runtime: Any) -> Dict[str, Any]:
    """Build run metadata persisted to the benchmark CSV."""
    return {
        "project": tuple(args.projects),
        "omic_types": tuple(args.layers),
        "outcome": tuple(args.outcome),
        "mode": args.mode,
        "fuser": args.fusion_type,
        "latent_size": args.latent,
        "variational": args.variational,
        "classification": args.classification,
        "denoising": args.denoising,
        "expose_modality_presence": args.expose_modality_presence,
        "evaluate_clinical_probes": args.evaluate_clinical_probes,
        "evaluate_missing_modality_robustness": getattr(
            args, "evaluate_missing_modality_robustness", False
        ),
        "dropout": args.dropout,
        "layer_dropout": args.layer_dropout,
        "latent_dropout": args.latent_dropout,
        "reduction": args.reduction,
        "activation": args.activation,
        "constant_bottleneck": args.constant_bottleneck,
        "task_type": args.task_type,
        "output_dim": args.output_dim,
        "asymmetry_factor": args.asymmetry_factor,
        "missing_values": args.missing_values,
        "divergence_target_weight": args.divergence_target_weight,
        "divergence_warmup_start": args.divergence_warmup_start,
        "divergence_warmup_epochs": args.divergence_warmup_epochs,
        "divergence_schedule_type": args.divergence_schedule_type,
        "divergence_mode": args.divergence_mode,
        "recon_loss_weight": args.recon_loss_weight,
        "recon_loss_type": args.recon_loss_type,
        "mutation_recon_loss": getattr(args, "mutation_recon_loss", "focal"),
        "mutation_focal_gamma": getattr(args, "mutation_focal_gamma", 2.0),
        "mutation_focal_alpha": getattr(args, "mutation_focal_alpha", -1.0),
        "cls_loss_weight": args.cls_loss_weight,
        "contrastive_loss_weight": args.contrastive_loss_weight,
        "cls_warmup_start": args.cls_warmup_start,
        "cls_warmup_epochs": args.cls_warmup_epochs,
        "kl_free_bits": args.kl_free_bits,
        "parallelism": runtime.parallelism,
        "world_size": runtime.world_size,
        "cv_splits": args.cv_splits,
        "cv_val_ratio": args.cv_val_ratio,
        "selection_metric": getattr(args, "selection_metric", "val_f1"),
        "umap_mode": args.umap_mode,
        "early_stop_warmup_epochs": args.early_stop_warmup_epochs,
    }


def initialize_run_results(unique_run_id: str, run_specs: Dict[str, Any]):
    """Create parameters list and initial run results payload."""
    parameters_list = list(run_specs.keys())
    run_results = {
        "id": unique_run_id,
        **run_specs,
    }
    return parameters_list, run_results


def build_crash_payload(exception: Exception) -> Dict[str, Any]:
    """Build crash metadata payload to record in run results."""
    crash_payload = {
        "_status": "crashed",
        "_exception": repr(exception),
        "_exception_type": type(exception).__name__,
        "_exception_message": str(exception),
    }

    tb_summary = traceback.extract_tb(exception.__traceback__)
    if tb_summary:
        last = tb_summary[-1]
        crash_payload["_exception_origin"] = (
            f"{last.filename}:{last.lineno} in {last.name}"
        )

    crash_payload["_traceback"] = "".join(
        traceback.format_exception(type(exception), exception, exception.__traceback__)
    )

    return crash_payload
