import os

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    average_precision_score,
    log_loss,
)
from chiomics.learning.layers import preprocess_modalities, compute_modality_presence
from chiomics.common.plots import plot_umap, plot_attention_heatmap
from chiomics.learning.utils import clustering
import warnings
from typing import Any, Dict
from sklearn.linear_model import LogisticRegression, Ridge
from chiomics.data.utils import get_omic, prefix_sample_index
from chiomics.common.distributed import unwrap_model


# Utility function to get underlying dataset from loader (handles Subset wrapper)
def get_underlying_dataset(loader):
    """
    Extract the underlying MultiOmicsDataset from a DataLoader.
    Handles Subset wrappers transparently.
    
    Returns the dataset which has attributes:
    - omics_tensors: list of omic feature tensors
    - y_oh: one-hot encoded targets
    - y_int: integer class labels
    - sample_ids: sample identifiers
    - feature_names: dict of feature names per omic
    - omics_keys: list of omic names
    """
    dataset = loader.dataset
    # If it's a Subset, unwrap to get the underlying dataset
    if hasattr(dataset, 'dataset'):
        return dataset.dataset
    return dataset


def _get_class_names(full_loader):
    """Extract class names from dataset metadata when available."""
    dataset = get_underlying_dataset(full_loader)
    class_names = getattr(dataset, "class_names", None)
    if class_names is None:
        return None
    return [str(name) for name in np.asarray(class_names)]


def _map_label_indices_to_names(label_indices, class_names):
    """Map numeric class IDs to class names; fallback to numeric string if out-of-range."""
    mapped = []
    for idx in np.asarray(label_indices, dtype=int):
        if 0 <= idx < len(class_names):
            mapped.append(class_names[idx])
        else:
            mapped.append(str(idx))
    return mapped


def _to_numpy_attention(attn_obj):
    """Convert attention payload (tensor/list/ndarray) to a numpy array."""
    if attn_obj is None:
        return None
    if isinstance(attn_obj, list):
        arrays = [_to_numpy_attention(item) for item in attn_obj]
        arrays = [arr for arr in arrays if arr is not None]
        if not arrays:
            return None
        return np.stack(arrays, axis=0)
    if torch.is_tensor(attn_obj):
        return attn_obj.detach().cpu().float().numpy()
    return np.asarray(attn_obj, dtype=float)


def _reduce_attention_to_heatmap(attn_array):
    """Reduce high-rank attention tensors into a 2D matrix suitable for plotting."""
    if attn_array is None:
        return None
    arr = np.asarray(attn_array, dtype=float)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim == 2:
        if arr.shape[0] == arr.shape[1]:
            return arr
        return arr.mean(axis=0, keepdims=True)
    if arr.ndim == 3:
        # Typical cases: [B, Q, K], [B, 1, K], [B, K, E]
        reduced = arr.mean(axis=0)
        if reduced.ndim == 1:
            return reduced.reshape(1, -1)
        return reduced
    # For >=4D tensors (e.g. [layers, B, heads, Q, K] or [B, heads, Q, K]),
    # average leading dimensions until a 2D matrix remains.
    while arr.ndim > 2:
        arr = arr.mean(axis=0)
    return arr


def _extract_attention_tokens(full_loader, n_rows, n_cols):
    """Build token labels from omics names when possible, with safe fallbacks."""
    dataset = get_underlying_dataset(full_loader)
    omics = [str(x) for x in getattr(dataset, "omics_keys", [])]

    def make_labels(n):
        if len(omics) == n:
            return omics
        if len(omics) + 1 == n:
            return ["CLS"] + omics
        return [f"token_{i}" for i in range(n)]

    x_labels = make_labels(n_cols)
    y_labels = make_labels(n_rows)
    return x_labels, y_labels


# ----------------------------------------------------------------------
# 1. Embedding extraction
# ----------------------------------------------------------------------
def extract_embeddings(model, full_loader, device):
    model = unwrap_model(model)
    model.eval()

    embeddings = []
    targets = []
    attention_maps = []

    with torch.no_grad():
        for batch in full_loader:
            *raw_x, y_oh, y_int = batch
            x, feature_masks, modality_presence = preprocess_modalities(raw_x, device)
            z = model.encode(
                x,
                modality_presence=modality_presence,
                feature_masks=feature_masks,
            )
            embeddings.append(z.cpu())
            targets.append(y_oh.cpu())  # Collect one-hot encoded targets
            if hasattr(model, "get_last_attention_map"):
                attn = model.get_last_attention_map()
                if attn is not None:
                    attention_maps.append(_to_numpy_attention(attn))

    embeddings = torch.cat(embeddings).numpy()
    targets = torch.cat(targets).numpy()

    # Replace any NaNs in embeddings with zeros to avoid downstream failures (UMAP, scikit-learn)
    if np.isnan(embeddings).any():
        warnings.warn("Embeddings contain NaNs; replacing NaNs with 0.0 for downstream evaluation...")
        embeddings = np.nan_to_num(embeddings, nan=0.0)

    return embeddings, targets, attention_maps


def save_latents(model, loaders, device, path) -> str:
    """Write the fused latent ``z`` of each split to one uncompressed ``.npz``.

    ``loaders`` maps a split name to an unshuffled loader over a ``Subset``; the
    file holds ``z_<split>``, ``y_<split>`` (class index) and ``ids_<split>``.
    """
    arrays = {}
    for split, loader in loaders.items():
        z, _, _ = extract_embeddings(model, loader, device)
        base, idx = loader.dataset.dataset, np.asarray(loader.dataset.indices)
        arrays[f"z_{split}"] = z.astype(np.float32)
        arrays[f"y_{split}"] = np.asarray(base.y_int)[idx].astype(np.int64)
        arrays[f"ids_{split}"] = np.asarray(base.sample_ids)[idx].astype(str)
        class_names = base.class_names
    if class_names is not None:
        arrays["class_names"] = np.asarray(class_names).astype(str)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)
    return str(path)


def plot_attention_maps_if_available(attention_maps, full_loader, run_id, filename_prefix="attention_map"):
    if not attention_maps:
        return

    reduced_maps = []
    for attn in attention_maps:
        reduced = _reduce_attention_to_heatmap(attn)
        if reduced is not None and reduced.ndim == 2:
            reduced_maps.append(reduced)

    if not reduced_maps:
        return

    # Keep only maps with same shape to avoid averaging incompatible strategies.
    shape_counts = {}
    for mat in reduced_maps:
        shape_counts[mat.shape] = shape_counts.get(mat.shape, 0) + 1
    best_shape = max(shape_counts.items(), key=lambda kv: kv[1])[0]
    same_shape = [mat for mat in reduced_maps if mat.shape == best_shape]
    mean_map = np.mean(np.stack(same_shape, axis=0), axis=0)

    x_labels, y_labels = _extract_attention_tokens(full_loader, mean_map.shape[0], mean_map.shape[1])
    plot_attention_heatmap(
        attention=mean_map,
        run_id=run_id,
        title="Fusion Attention Map (mean over eval batches)",
        filename=filename_prefix,
        x_labels=x_labels,
        y_labels=y_labels,
    )


# ----------------------------------------------------------------------
# 2. Evaluate model head (optional)
# ----------------------------------------------------------------------
def concordance_index(event_times, predicted_scores, event_observed) -> float:
    """Harrell's C-index (higher risk score = worse prognosis / shorter time)."""
    event_times = np.asarray(event_times, dtype=float).reshape(-1)
    predicted_scores = np.asarray(predicted_scores, dtype=float).reshape(-1)
    event_observed = np.asarray(event_observed, dtype=int).reshape(-1)
    n = len(event_times)
    if n < 2 or event_observed.sum() == 0:
        return float("nan")

    comparable = 0
    concordant = 0
    tied = 0
    for i in range(n):
        if event_observed[i] != 1:
            continue
        for j in range(n):
            if event_times[i] == event_times[j]:
                continue
            # i has an event and fails before j
            if event_times[i] < event_times[j]:
                comparable += 1
                if predicted_scores[i] > predicted_scores[j]:
                    concordant += 1
                elif predicted_scores[i] == predicted_scores[j]:
                    tied += 1
    if comparable == 0:
        return float("nan")
    return float((concordant + 0.5 * tied) / comparable)


def evaluate_model_head(model, full_loader, device, task_type: str = "binary"):
    """Evaluate the model's own classification / survival head."""
    model = unwrap_model(model)
    model.eval()

    all_preds = []
    all_targets = []
    all_events = []

    with torch.no_grad():
        for batch in full_loader:
            *raw_x, y_oh, y_int = batch
            x, feature_masks, modality_presence = preprocess_modalities(raw_x, device)
            y_pred = model.predict(
                x,
                modality_presence=modality_presence,
                feature_masks=feature_masks,
            )
            all_preds.append(y_pred.cpu())
            all_targets.append(y_oh.cpu())
            all_events.append(y_int.cpu())

    preds = torch.cat(all_preds)
    batch_targets = torch.cat(all_targets).numpy()
    events = torch.cat(all_events).numpy().reshape(-1)

    # Defensive: replace NaNs / infs in logits before softmax
    preds = torch.nan_to_num(preds, nan=0.0, posinf=1e6, neginf=-1e6)

    if task_type == "survival":
        risk = preds.view(-1).numpy()
        times = batch_targets.reshape(-1).astype(float)
        usable = (events >= 0) & np.isfinite(times)
        c_index = concordance_index(times[usable], risk[usable], (events[usable] > 0).astype(int))
        return {
            "head_cindex": c_index,
            "head_auc": float("nan"),
            "head_accuracy": float("nan"),
            # Alias so existing selection/reporting keys keep working.
            "head_f1": c_index,
        }

    # Drop unlabeled rows (y_int sentinel -1) before classification metrics.
    labeled = events >= 0
    if not np.any(labeled):
        return _nan_head_metrics()
    preds = preds[labeled]
    batch_targets = batch_targets[labeled]
    events = events[labeled]

    # Binary heads output a single logit; multiclass heads output one logit per class.
    if preds.ndim == 1 or preds.shape[1] == 1:
        logits = preds.view(-1)
        probs_pos = torch.sigmoid(logits).numpy()
        probs_pos = np.nan_to_num(probs_pos, nan=0.0, posinf=1.0, neginf=0.0)

        if batch_targets.ndim == 2 and batch_targets.shape[1] > 1:
            true_binary = batch_targets[:, -1].astype(int)
        else:
            true_binary = batch_targets.reshape(-1).astype(int)

        pred_binary = (probs_pos >= 0.5).astype(int)
        try:
            auc = roc_auc_score(true_binary, probs_pos)
        except Exception:
            auc = np.nan

        return {
            "head_accuracy": accuracy_score(true_binary, pred_binary),
            "head_auc": auc,
            "head_f1": _safe_f1_score(true_binary, pred_binary),
        }

    probs = torch.softmax(preds, dim=1).numpy()
    # Ensure probs has no NaN entries (convert NaN to 0.0)
    if np.isnan(probs).any():
        probs = np.nan_to_num(probs, nan=0.0, posinf=1e6, neginf=-1e6)

    true_classes = np.argmax(batch_targets, axis=1)
    pred_classes = np.argmax(preds.numpy(), axis=1)

    # Compute per-class AUC defensively
    aucs = []
    for i in range(probs.shape[1]):
        try:
            auc_i = roc_auc_score(batch_targets[:, i], probs[:, i])
        except Exception:
            auc_i = np.nan
        aucs.append(auc_i)

    auc = np.nanmean(aucs)

    return {
        "head_accuracy": accuracy_score(true_classes, pred_classes),
        "head_auc": auc,
        "head_f1": _safe_f1_score(true_classes, pred_classes),
    }


# ----------------------------------------------------------------------
# 3. Evaluate embeddings with linear probe(s)
# ----------------------------------------------------------------------
def evaluate_linear_probe(embeddings, targets, prefix="probe"):
    clf = LogisticRegression(max_iter=5000)
    clf.fit(embeddings, targets)

    preds = clf.predict(embeddings)
    probs = clf.predict_proba(embeddings)

    metrics = {
        f"{prefix}_accuracy": accuracy_score(targets, preds),
        f"{prefix}_f1": _safe_f1_score(targets, preds),
    }

    try:
        if probs.shape[1] == 2:
            metrics[f"{prefix}_auc"] = roc_auc_score(targets, probs[:, 1])
        else:
            metrics[f"{prefix}_auc"] = roc_auc_score(
                targets,
                probs,
                multi_class="ovr"
            )
    except ValueError:
        metrics[f"{prefix}_auc"] = np.nan

    return metrics


def evaluate_linear_probe_train_test(
    train_embeddings,
    train_targets,
    test_embeddings,
    test_targets,
    prefix="probe",
):
    clf = LogisticRegression(max_iter=5000)
    clf.fit(train_embeddings, train_targets)

    preds = clf.predict(test_embeddings)
    probs = clf.predict_proba(test_embeddings)

    metrics = {
        f"{prefix}_accuracy": accuracy_score(test_targets, preds),
        f"{prefix}_f1": _safe_f1_score(test_targets, preds),
    }
    classes = np.asarray(clf.classes_).astype(int)
    n_cls = int(max(classes.max(), np.max(test_targets)) + 1)
    full_probs = np.zeros((probs.shape[0], n_cls))
    full_probs[:, classes] = probs
    metrics[f"{prefix}_log_loss"] = _safe_log_loss(test_targets, full_probs)

    try:
        if probs.shape[1] == 2:
            metrics[f"{prefix}_auc"] = roc_auc_score(test_targets, probs[:, 1])
        else:
            metrics[f"{prefix}_auc"] = roc_auc_score(
                test_targets,
                probs,
                multi_class="ovr"
            )
    except ValueError:
        metrics[f"{prefix}_auc"] = np.nan

    return metrics


def _safe_log_loss(y_true, probs) -> float:
    """Multiclass log-loss over the full label set implied by ``probs`` columns."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.shape[0] == 0:
        return float("nan")
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    try:
        return float(log_loss(np.asarray(y_true).astype(int), probs,
                              labels=np.arange(probs.shape[1])))
    except ValueError:
        return float("nan")


# MLP probe: one hidden layer of 128 ReLU units on standardised embeddings,
# L2 1e-3, no early stopping.
MLP_PROBE_HIDDEN = 128
MLP_PROBE_ALPHA = 1e-3
MLP_PROBE_MAX_ITER = 500
MLP_PROBE_RANDOM_STATE = 0


def evaluate_mlp_probe_train_test(
    train_embeddings,
    train_targets,
    test_embeddings,
    test_targets,
    prefix="probe_mlp",
):
    """Held-out nonlinear probe: fitted on train embeddings only, scored on test."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(MLP_PROBE_HIDDEN,),
            alpha=MLP_PROBE_ALPHA,
            max_iter=MLP_PROBE_MAX_ITER,
            random_state=MLP_PROBE_RANDOM_STATE,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(train_embeddings, train_targets)
    preds = clf.predict(test_embeddings)
    probs = clf.predict_proba(test_embeddings)
    classes = np.asarray(clf.classes_).astype(int)
    metrics = {
        f"{prefix}_accuracy": accuracy_score(test_targets, preds),
        f"{prefix}_f1": _safe_f1_score(test_targets, preds),
    }
    n_cls = int(max(classes.max(), np.max(test_targets)) + 1)
    full = np.zeros((probs.shape[0], n_cls))
    full[:, classes] = probs
    metrics[f"{prefix}_log_loss"] = _safe_log_loss(test_targets, full)
    return metrics


def extract_modality_embeddings(model, loader, device):
    """Concatenated per-modality encoder outputs (posterior means if variational).

    Absent modalities are zero, as the fusion block sees them (A1 diagnostic).
    """
    model = unwrap_model(model)
    model.eval()
    xvae = model.xvae
    feats, targets = [], []
    with torch.no_grad():
        for batch in loader:
            *raw_x, y_oh, _y_int = batch
            x, _feature_masks, modality_presence = preprocess_modalities(raw_x, device)
            per_mod = []
            for i, (encoder, xi) in enumerate(zip(xvae.encoders, x)):
                out = encoder(xi)
                mean = out[0] if isinstance(out, tuple) else out
                if modality_presence is not None:
                    mean = mean * modality_presence[:, i:i + 1].to(mean.dtype)
                per_mod.append(mean)
            feats.append(torch.cat(per_mod, dim=1).cpu())
            targets.append(y_oh.cpu())
    feats = np.nan_to_num(torch.cat(feats).numpy(), nan=0.0)
    return feats, torch.cat(targets).numpy()


def _get_eval_sample_ids(full_loader):
    """Return sample IDs that correspond to the order of embeddings from full_loader."""
    dataset = full_loader.dataset
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        base_dataset = dataset.dataset
        indices = np.asarray(dataset.indices)
        sample_ids = np.asarray(base_dataset.sample_ids)
        return sample_ids[indices]

    if hasattr(dataset, "sample_ids"):
        return np.asarray(dataset.sample_ids)

    return None


def _parse_project_from_sample_id(sample_id) -> str:
    """Extract cohort/project token from a prefixed sample id."""
    parts = str(sample_id).split("::")
    return parts[0] if parts else str(sample_id)


def _resolve_f1_average(y_true, y_pred=None, *, n_classes: int = None) -> str:
    """Choose sklearn F1 ``average``.

    Prefer an explicit ``n_classes`` from the model head / training label set
    when available so a per-cohort slice that happens to contain only two of
    four stage classes still uses macro averaging (matching the report path).
    Falls back to observed-label cardinality only when ``n_classes`` is None.
    """
    if n_classes is not None and int(n_classes) > 2:
        return "macro"
    if n_classes is not None and int(n_classes) <= 2:
        return "binary"
    y_true = np.asarray(y_true).reshape(-1)
    parts = [y_true]
    if y_pred is not None:
        parts.append(np.asarray(y_pred).reshape(-1))
    combined = np.concatenate(parts)
    if combined.size == 0:
        return "binary"
    if np.issubdtype(combined.dtype, np.floating):
        combined = combined[np.isfinite(combined)]
    n_unique = len(np.unique(combined.astype(int, copy=False)))
    return "binary" if n_unique <= 2 else "macro"


def _safe_f1_score(y_true, y_pred, *, zero_division=0, n_classes: int = None) -> float:
    """F1 with ``average`` selected consistently with ``_compute_head_metrics``."""
    average = _resolve_f1_average(y_true, y_pred, n_classes=n_classes)
    kwargs = {"average": average, "zero_division": zero_division}
    if average == "macro" and n_classes is not None and int(n_classes) > 2:
        kwargs["labels"] = np.arange(int(n_classes))
    return float(f1_score(y_true, y_pred, **kwargs))


def _labeled_mask(y_true: np.ndarray) -> np.ndarray:
    """Boolean mask for labeled samples (excludes sentinel code ``-1``)."""
    arr = np.asarray(y_true).reshape(-1)
    return arr >= 0


def _nan_head_metrics() -> Dict[str, float]:
    return {
        "head_accuracy": float("nan"),
        "head_auc": float("nan"),
        "head_ap": float("nan"),
        "head_f1": float("nan"),
        "head_f1_macro": float("nan"),
    }


def _safe_nanmean(values) -> float:
    """Mean ignoring NaNs; returns NaN when no finite values (no RuntimeWarning)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _safe_roc_auc(y_true, y_score) -> float:
    """ROC AUC that returns NaN when y_true has a single class (no sklearn warning)."""
    y_true = np.asarray(y_true).reshape(-1)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _compute_head_metrics(y_true: np.ndarray, preds: torch.Tensor) -> Dict[str, float]:
    """Compute pooled head metrics from integer labels and raw model outputs."""
    preds = torch.nan_to_num(preds, nan=0.0, posinf=1e6, neginf=-1e6)
    y_true = np.asarray(y_true).reshape(-1)

    # Unlabeled rows use categorical code -1; including them makes sklearn treat
    # binary tasks as multiclass ({-1, 0, 1}) and breaks average="binary".
    labeled = _labeled_mask(y_true)
    if not np.any(labeled):
        return _nan_head_metrics()
    y_true = y_true[labeled]
    preds = preds[labeled]

    if preds.ndim == 1 or preds.shape[1] == 1:
        logits = preds.view(-1)
        probs_pos = torch.sigmoid(logits).numpy()
        probs_pos = np.nan_to_num(probs_pos, nan=0.0, posinf=1.0, neginf=0.0)
        true_binary = y_true.astype(int)
        pred_binary = (probs_pos >= 0.5).astype(int)
        try:
            ap = float(average_precision_score(true_binary, probs_pos))
        except Exception:
            ap = float("nan")
        return {
            "head_accuracy": float(accuracy_score(true_binary, pred_binary)),
            "head_auc": _safe_roc_auc(true_binary, probs_pos),
            "head_log_loss": _safe_log_loss(
                true_binary, np.stack([1.0 - probs_pos, probs_pos], axis=1)
            ),
            "head_ap": ap,
            "head_f1": _safe_f1_score(true_binary, pred_binary),
            # ``head_f1`` is positive-class F1 for binary heads. Comparisons
            # against macro-averaged classical baselines need the macro variant,
            # which is a different number on imbalanced endpoints.
            "head_f1_macro": float(
                f1_score(
                    true_binary,
                    pred_binary,
                    average="macro",
                    zero_division=0,
                    labels=(0, 1),
                )
            ),
        }

    probs = torch.softmax(preds, dim=1).numpy()
    probs = np.nan_to_num(probs, nan=0.0, posinf=1e6, neginf=-1e6)
    true_classes = y_true.astype(int)
    pred_classes = np.argmax(preds.numpy(), axis=1)

    aucs = [
        _safe_roc_auc((true_classes == i).astype(int), probs[:, i])
        for i in range(probs.shape[1])
    ]

    macro_f1 = float(
        f1_score(
            true_classes,
            pred_classes,
            average="macro",
            zero_division=0,
            labels=np.arange(probs.shape[1]),
        )
    )
    return {
        "head_accuracy": float(accuracy_score(true_classes, pred_classes)),
        "head_auc": _safe_nanmean(aucs),
        "head_log_loss": _safe_log_loss(true_classes, probs),
        "head_ap": float("nan"),
        "head_f1": macro_f1,
        "head_f1_macro": macro_f1,
    }


def _subset_prevalence(y_true: np.ndarray) -> Dict[str, float]:
    """Sample count and positive-class prevalence for a labeled subset."""
    arr = np.asarray(y_true).reshape(-1)
    arr = arr[_labeled_mask(arr)]
    n_samples = int(arr.size)
    if n_samples == 0:
        return {
            "n_samples": 0,
            "n_positive": 0,
            "prevalence": float("nan"),
        }
    # Binary / integer labels: treat the maximum class index as the "positive"
    # class for prevalence reporting (matches binary status_h = deceased).
    positive_label = int(np.max(arr)) if n_samples else 1
    n_positive = int(np.sum(arr == positive_label))
    return {
        "n_samples": n_samples,
        "n_positive": n_positive,
        "prevalence": float(n_positive) / float(n_samples) if n_samples else float("nan"),
    }


def _ablate_modalities(clean_x, feature_masks, modality_presence, ablate_indices):
    """Zero out selected modalities and rebuild presence masks."""
    clean_x = list(clean_x)
    feature_masks = list(feature_masks)
    for idx in ablate_indices:
        clean_x[idx] = torch.zeros_like(clean_x[idx])
        feature_masks[idx] = torch.zeros_like(feature_masks[idx])
    modality_presence = compute_modality_presence(feature_masks)
    return clean_x, feature_masks, modality_presence


def _collect_head_predictions(
    model,
    loader,
    device,
    ablate_indices=None,
    sample_mask=None,
):
    """Run the classification head and return aligned preds, labels, sample ids."""
    model = unwrap_model(model)
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            *raw_x, y_oh, y_int = batch
            x, feature_masks, modality_presence = preprocess_modalities(raw_x, device)
            if ablate_indices:
                x, feature_masks, modality_presence = _ablate_modalities(
                    x, feature_masks, modality_presence, ablate_indices
                )
            y_pred = model.predict(
                x,
                modality_presence=modality_presence,
                feature_masks=feature_masks,
            )
            all_preds.append(y_pred.cpu())
            all_targets.append(y_int.cpu() if y_int is not None else torch.argmax(y_oh, dim=1).cpu())

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets).numpy()
    sample_ids = _get_eval_sample_ids(loader)
    if sample_ids is None:
        sample_ids = np.arange(len(targets))

    if sample_mask is not None:
        sample_mask = np.asarray(sample_mask, dtype=bool)
        preds = preds[sample_mask]
        targets = targets[sample_mask]
        sample_ids = sample_ids[sample_mask]

    return preds, targets, sample_ids


def per_cohort_base_rate_baseline(
    loader,
    device=None,
) -> Dict[str, Dict[str, float]]:
    """Majority-class-per-cohort baseline using training-fold labels when available."""
    del device
    sample_ids = _get_eval_sample_ids(loader)
    if sample_ids is None:
        return {}

    dataset = get_underlying_dataset(loader)
    indices = loader.dataset.indices if hasattr(loader.dataset, "indices") else np.arange(len(dataset))
    y_int = dataset.y_int.numpy()[indices]
    cohorts = np.array([_parse_project_from_sample_id(sid) for sid in sample_ids])

    metrics = {}
    for cohort in sorted(set(cohorts)):
        mask = cohorts == cohort
        if not np.any(mask):
            continue
        labels = y_int[mask]
        labels = labels[_labeled_mask(labels)]
        if labels.size == 0:
            continue
        majority = int(np.bincount(labels.astype(int)).argmax())
        preds = np.full(labels.shape, majority, dtype=int)
        metrics[cohort] = {
            "baseline_accuracy": float(accuracy_score(labels, preds)),
            "baseline_f1": _safe_f1_score(labels, preds),
            "n": int(labels.size),
            "majority_class": majority,
        }
    return metrics


def evaluate_model_head_per_cohort(model, loader, device) -> Dict[str, Any]:
    """Evaluate head metrics pooled and per cohort, with majority baselines."""
    preds, targets, sample_ids = _collect_head_predictions(model, loader, device)
    pooled = _compute_head_metrics(targets, preds)

    baselines = per_cohort_base_rate_baseline(loader, device=device)

    cohorts = np.array([_parse_project_from_sample_id(sid) for sid in sample_ids])
    per_cohort = {}
    for cohort in sorted(set(cohorts)):
        mask = cohorts == cohort
        if mask.sum() < 2:
            continue
        cohort_metrics = _compute_head_metrics(targets[mask], preds[mask])
        if cohort in baselines:
            cohort_metrics.update(baselines[cohort])
        per_cohort[cohort] = cohort_metrics

    return {"pooled": pooled, "per_cohort": per_cohort, "baselines": baselines}


def evaluate_missing_modality_robustness(
    model,
    loader,
    device,
    omics_keys,
) -> Dict[str, Any]:
    """Score head performance under synthetic modality dropout and natural missingness."""
    model = unwrap_model(model)
    omics_keys = list(omics_keys)
    results: Dict[str, Any] = {"scenarios": {}}

    # Baseline: all modalities as observed in the batch.
    preds, targets, sample_ids = _collect_head_predictions(model, loader, device)
    results["scenarios"]["all_present"] = {
        "ablated": [],
        **_compute_head_metrics(targets, preds),
        **_subset_prevalence(targets),
    }

    # Synthetic leave-one-modality-out ablations.
    for idx, modality in enumerate(omics_keys):
        ablated_preds, ablated_targets, _ = _collect_head_predictions(
            model, loader, device, ablate_indices=[idx]
        )
        results["scenarios"][f"drop_{modality}"] = {
            "ablated": [modality],
            **_compute_head_metrics(ablated_targets, ablated_preds),
            **_subset_prevalence(ablated_targets),
        }

    # Natural missingness: compare samples with vs without each modality present.
    model.eval()
    natural_masks = {m: [] for m in omics_keys}
    natural_targets = []
    natural_preds = []

    with torch.no_grad():
        for batch in loader:
            *raw_x, y_oh, y_int = batch
            x, feature_masks, modality_presence = preprocess_modalities(raw_x, device)
            y_pred = model.predict(
                x,
                modality_presence=modality_presence,
                feature_masks=feature_masks,
            )
            natural_preds.append(y_pred.cpu())
            natural_targets.append(
                y_int.cpu() if y_int is not None else torch.argmax(y_oh, dim=1).cpu()
            )
            presence = modality_presence.cpu().numpy()
            for i, modality in enumerate(omics_keys):
                natural_masks[modality].append(presence[:, i] > 0)

    natural_preds = torch.cat(natural_preds)
    natural_targets = torch.cat(natural_targets).numpy()
    for modality in omics_keys:
        mask = np.concatenate(natural_masks[modality]).astype(bool)
        if mask.sum() < 2 or (~mask).sum() < 2:
            continue
        results["scenarios"][f"natural_present_{modality}"] = {
            "ablated": [],
            "subset": "present",
            **_compute_head_metrics(natural_targets[mask], natural_preds[mask]),
            **_subset_prevalence(natural_targets[mask]),
        }
        results["scenarios"][f"natural_absent_{modality}"] = {
            "ablated": [],
            "subset": "absent",
            **_compute_head_metrics(natural_targets[~mask], natural_preds[~mask]),
            **_subset_prevalence(natural_targets[~mask]),
        }

    results["per_cohort_baseline"] = per_cohort_base_rate_baseline(loader, device)
    head_detail = evaluate_model_head_per_cohort(model, loader, device)
    results["per_cohort_head"] = head_detail.get("per_cohort", {})
    return results


def _load_clinical_targets(projects, clinical_variables):
    """Load and concatenate selected clinical targets across projects."""
    clinical_frames = []
    for project_idx, project in enumerate(projects):
        try:
            clinical_df = get_omic(project, "clinical", preprocess=False)
        except Exception:
            continue
        cols = [c for c in clinical_variables if c in clinical_df.columns]
        if not cols:
            continue
        clinical_df = clinical_df[cols].copy()
        clinical_df.index = prefix_sample_index(project, project_idx, clinical_df.index)
        clinical_frames.append(clinical_df)

    if not clinical_frames:
        return pd.DataFrame(columns=clinical_variables)

    combined = pd.concat(clinical_frames, axis=0)
    combined = combined[~combined.index.duplicated(keep="first")]
    return combined


def _clean_regression_targets(y_series):
    return pd.to_numeric(y_series, errors="coerce")


def _clean_classification_targets(y_series):
    y = y_series.astype("string").str.strip()
    return y.mask(y.isin(["", "NA", "nan"]))


def _eval_regression_probe(train_X, train_y, test_X, test_y):
    reg = Ridge(alpha=1.0)
    reg.fit(train_X, train_y)
    preds = reg.predict(test_X)
    return {
        "n_train_samples": int(len(train_y)),
        "n_test_samples": int(len(test_y)),
        "r2": float(r2_score(test_y, preds)),
        "mae": float(mean_absolute_error(test_y, preds)),
        "rmse": float(np.sqrt(mean_squared_error(test_y, preds))),
    }


def _eval_classification_probe(train_X, train_y, test_X, test_y):
    categories = pd.unique(train_y)
    train_codes = pd.Categorical(train_y, categories=categories).codes
    test_codes = pd.Categorical(test_y, categories=categories).codes

    unseen_mask = test_codes < 0
    if unseen_mask.any():
        keep = ~unseen_mask
        test_X = test_X[keep]
        test_y = test_y[keep]
        test_codes = test_codes[keep]

    if len(test_y) == 0:
        return None

    clf = LogisticRegression(max_iter=5000)
    clf.fit(train_X, train_codes)
    preds = clf.predict(test_X)

    out = {
        "n_train_samples": int(len(train_y)),
        "n_test_samples": int(len(test_y)),
        "n_classes": int(len(categories)),
        "accuracy": float(accuracy_score(test_codes, preds)),
        "f1_macro": float(f1_score(test_codes, preds, average="macro")),
    }

    try:
        probs = clf.predict_proba(test_X)
        if probs.shape[1] == 2:
            out["auc"] = float(roc_auc_score(test_codes, probs[:, 1]))
        elif probs.shape[1] > 2:
            out["auc"] = float(roc_auc_score(test_codes, probs, multi_class="ovr"))
        else:
            out["auc"] = np.nan
    except Exception:
        out["auc"] = np.nan

    return out


def _eval_regression_probe_in_sample(X, y):
    reg = Ridge(alpha=1.0)
    reg.fit(X, y)
    preds = reg.predict(X)
    return {
        "n_samples": int(len(y)),
        "r2": float(r2_score(y, preds)),
        "mae": float(mean_absolute_error(y, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y, preds))),
    }


def _eval_classification_probe_in_sample(X, y):
    clf = LogisticRegression(max_iter=5000)
    clf.fit(X, y)
    preds = clf.predict(X)

    out = {
        "n_samples": int(len(y)),
        "n_classes": int(len(np.unique(y))),
        "accuracy": float(accuracy_score(y, preds)),
        "f1_macro": float(f1_score(y, preds, average="macro")),
    }

    try:
        probs = clf.predict_proba(X)
        if probs.shape[1] == 2:
            out["auc"] = float(roc_auc_score(y, probs[:, 1]))
        elif probs.shape[1] > 2:
            out["auc"] = float(roc_auc_score(y, probs, multi_class="ovr"))
        else:
            out["auc"] = np.nan
    except Exception:
        out["auc"] = np.nan

    return out


def evaluate_clinical_linear_probes(
    test_embeddings,
    test_loader,
    projects,
    train_embeddings=None,
    train_loader=None,
):
    """
    Evaluate selected clinical variables from embeddings using independent
    linear probes (classifier/regressor per task).

    When train embeddings and loader are provided, probes are fit on the
    training fold and evaluated on the held-out fold. Otherwise, probes fall
    back to in-sample resubstitution on the test embeddings.
    """
    clinical_variables = [
        "years_to_birth",
        "Tumor_purity",
        "gender",
        "ethnicity",
        "overall_survival",
        "status",
    ]
    regression_targets = {"years_to_birth", "Tumor_purity", "overall_survival"}
    held_out = train_embeddings is not None and train_loader is not None

    test_sample_ids = _get_eval_sample_ids(test_loader)
    if test_sample_ids is None:
        return {"_error": "sample_ids_unavailable"}

    train_sample_ids = None
    if held_out:
        train_sample_ids = _get_eval_sample_ids(train_loader)
        if train_sample_ids is None:
            held_out = False

    clinical_df = _load_clinical_targets(projects, clinical_variables)
    if clinical_df.empty:
        return {"_error": "clinical_data_unavailable"}

    metrics = {"evaluation": "held_out" if held_out else "in_sample"}
    for target in clinical_variables:
        if target not in clinical_df.columns:
            metrics[target] = {"status": "skipped", "reason": "missing_column"}
            continue

        if held_out:
            y_train_series = clinical_df[target].reindex(train_sample_ids)
            y_test_series = clinical_df[target].reindex(test_sample_ids)

            if target in regression_targets:
                y_train = _clean_regression_targets(y_train_series)
                y_test = _clean_regression_targets(y_test_series)
                train_mask = ~y_train.isna()
                test_mask = ~y_test.isna()
                n_train = int(train_mask.sum())
                n_test = int(test_mask.sum())
                if n_train < 3 or n_test < 3:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "insufficient_samples",
                        "n_train_samples": n_train,
                        "n_test_samples": n_test,
                    }
                    continue

                probe_metrics = _eval_regression_probe(
                    train_embeddings[train_mask.to_numpy()],
                    y_train[train_mask].to_numpy(dtype=float),
                    test_embeddings[test_mask.to_numpy()],
                    y_test[test_mask].to_numpy(dtype=float),
                )
                metrics[target] = {
                    "task": "regression",
                    "status": "ok",
                    **probe_metrics,
                }
            else:
                y_train = _clean_classification_targets(y_train_series)
                y_test = _clean_classification_targets(y_test_series)
                train_mask = ~y_train.isna()
                test_mask = ~y_test.isna()
                n_train = int(train_mask.sum())
                n_test = int(test_mask.sum())
                if n_train < 3 or n_test < 3:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "insufficient_samples",
                        "n_train_samples": n_train,
                        "n_test_samples": n_test,
                    }
                    continue

                y_train_vals = y_train[train_mask]
                if y_train_vals.nunique() < 2:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "single_class",
                        "n_train_samples": n_train,
                        "n_test_samples": n_test,
                    }
                    continue

                probe_metrics = _eval_classification_probe(
                    train_embeddings[train_mask.to_numpy()],
                    y_train_vals.to_numpy(),
                    test_embeddings[test_mask.to_numpy()],
                    y_test[test_mask].to_numpy(),
                )
                if probe_metrics is None:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "no_evaluable_test_samples",
                        "n_train_samples": n_train,
                        "n_test_samples": 0,
                    }
                    continue

                metrics[target] = {
                    "task": "classification",
                    "status": "ok",
                    **probe_metrics,
                }
        else:
            y_series = clinical_df[target].reindex(test_sample_ids)

            if target in regression_targets:
                y = _clean_regression_targets(y_series)
                valid_mask = ~y.isna()
                if int(valid_mask.sum()) < 3:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "insufficient_samples",
                        "n_samples": int(valid_mask.sum()),
                    }
                    continue

                X = test_embeddings[valid_mask.to_numpy()]
                y_vals = y[valid_mask].to_numpy(dtype=float)
                metrics[target] = {
                    "task": "regression",
                    "status": "ok",
                    **_eval_regression_probe_in_sample(X, y_vals),
                }
            else:
                y = _clean_classification_targets(y_series)
                valid_mask = ~y.isna()
                if int(valid_mask.sum()) < 3:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "insufficient_samples",
                        "n_samples": int(valid_mask.sum()),
                    }
                    continue

                y_vals = y[valid_mask]
                if y_vals.nunique() < 2:
                    metrics[target] = {
                        "status": "skipped",
                        "reason": "single_class",
                        "n_samples": int(valid_mask.sum()),
                    }
                    continue

                X = test_embeddings[valid_mask.to_numpy()]
                y_codes = pd.Categorical(y_vals).codes
                metrics[target] = {
                    "task": "classification",
                    "status": "ok",
                    **_eval_classification_probe_in_sample(X, y_codes),
                }

    return metrics


# ----------------------------------------------------------------------
# 4. Clustering & visualization
# ----------------------------------------------------------------------
def evaluate_clustering_and_umap(
    embeddings,
    labels,
    run_id,
    umap_mode="test",
    all_embeddings=None,
    all_labels=None,
    plot_labels=None,
    all_plot_labels=None,
    train_embeddings=None,
):
    labels_for_plot = plot_labels if plot_labels is not None else labels
    all_labels_for_plot = all_plot_labels if all_plot_labels is not None else all_labels

    if umap_mode == "all" and all_embeddings is not None and all_labels is not None:
        plot_umap(all_embeddings, all_labels_for_plot, run_id, "UMAP (all data)", filename="umap_all")
    elif umap_mode == "train_test" and train_embeddings is not None:
        plot_umap(
            embeddings,
            labels_for_plot,
            run_id,
            "UMAP (fit train -> transform test)",
            filename="umap_train_fit_test",
            fit_embeddings=train_embeddings,
        )
    else:
        plot_umap(embeddings, labels_for_plot, run_id, "UMAP (test)", filename="umap_test")

    return clustering(embeddings, labels)


# ----------------------------------------------------------------------
# 5. Master evaluation function
# ----------------------------------------------------------------------
def evaluate_model(
    model,
    test_loader,
    run_id,
    device,
    projects,
    evaluate_head=True,
    evaluate_probes=True,
    evaluate_clinical_probes=True,
    run_missing_modality_robustness=False,
    probe_train_loader=None,
    umap_mode="test",
    all_loader=None,
    task_type="multiclass",
    evaluate_mlp_probe=False,
    evaluate_modality_probes=False,
):
    results = {}

    # ---- 1. Extract embeddings ----
    embeddings, batch_targets, test_attention_maps = extract_embeddings(model, test_loader, device)

    # Convert one-hot encoded targets to class indices to match embeddings length
    true_labels = np.argmax(batch_targets, axis=1)
    class_names = _get_class_names(test_loader)
    umap_labels = (
        _map_label_indices_to_names(true_labels, class_names)
        if class_names is not None
        else true_labels
    )

    plot_attention_maps_if_available(
        test_attention_maps,
        test_loader,
        run_id,
        filename_prefix="attention_map_test",
    )

    # ---- 2. Visualization + Clustering ----
    all_embeddings = None
    all_labels = None
    if umap_mode == "all" and all_loader is not None:
        all_embeddings, all_targets, _ = extract_embeddings(model, all_loader, device)
        all_labels = np.argmax(all_targets, axis=1)

    all_umap_labels = (
        _map_label_indices_to_names(all_labels, class_names)
        if all_labels is not None and class_names is not None
        else all_labels
    )

    train_embeddings = None
    if umap_mode == "train_test" and probe_train_loader is not None:
        train_embeddings, _, _ = extract_embeddings(model, probe_train_loader, device)

    clustering_results = evaluate_clustering_and_umap(
        embeddings,
        true_labels,
        run_id,
        umap_mode=umap_mode,
        all_embeddings=all_embeddings,
        all_labels=all_labels,
        plot_labels=umap_labels,
        all_plot_labels=all_umap_labels,
        train_embeddings=train_embeddings,
    )
    results.update(clustering_results)

    # ---- 3. Evaluate model head (OPTIONAL) ----
    if evaluate_head and task_type == "survival":
        # Cox head: Harrell's c-index on the *test* fold (-> test_head_cindex).
        # The classification path below would score a 1-d risk as class logits.
        results.update(
            evaluate_model_head(model, test_loader, device, task_type="survival")
        )
    elif evaluate_head:
        head_detail = evaluate_model_head_per_cohort(model, test_loader, device)
        results.update(head_detail["pooled"])
        for cohort, cohort_metrics in head_detail.get("per_cohort", {}).items():
            for metric_name, value in cohort_metrics.items():
                results[f"head_{cohort}_{metric_name}"] = value

    # ---- 3b. Missing-modality robustness (OPTIONAL) ----
    if run_missing_modality_robustness:
        dataset = get_underlying_dataset(test_loader)
        omics_keys = list(getattr(dataset, "omics_keys", []) or [])
        if omics_keys:
            results["missing_modality_robustness"] = evaluate_missing_modality_robustness(
                model,
                test_loader,
                device,
                omics_keys,
            )
        else:
            results["missing_modality_robustness"] = {"status": "omics_keys_unavailable"}

    # ---- 4. Embedding-based downstream linear probes ----
    if evaluate_probes:
        if probe_train_loader is not None:
            train_probe_embeddings, train_probe_targets, _ = extract_embeddings(model, probe_train_loader, device)
            train_probe_labels = np.argmax(train_probe_targets, axis=1)
            probe_results = evaluate_linear_probe_train_test(
                train_probe_embeddings,
                train_probe_labels,
                embeddings,
                true_labels,
                prefix="probe_main",
            )
            if evaluate_mlp_probe:
                probe_results.update(
                    evaluate_mlp_probe_train_test(
                        train_probe_embeddings,
                        train_probe_labels,
                        embeddings,
                        true_labels,
                        prefix="probe_mlp",
                    )
                )
            if evaluate_modality_probes:
                mod_train, mod_train_t = extract_modality_embeddings(
                    model, probe_train_loader, device
                )
                mod_test, _ = extract_modality_embeddings(model, test_loader, device)
                mod_train_y = np.argmax(mod_train_t, axis=1)
                probe_results.update(
                    evaluate_linear_probe_train_test(
                        mod_train, mod_train_y, mod_test, true_labels,
                        prefix="probe_modcat",
                    )
                )
                probe_results.update(
                    evaluate_mlp_probe_train_test(
                        mod_train, mod_train_y, mod_test, true_labels,
                        prefix="probe_modcat_mlp",
                    )
                )
        else:
            warnings.warn(
                "probe_train_loader is unavailable; probe_main metrics are in-sample "
                "resubstitution scores on the test embeddings, not held-out linear-probe "
                "performance.",
                stacklevel=2,
            )
            probe_results = evaluate_linear_probe(
                embeddings,
                true_labels,
                prefix="probe_main"
            )
        results.update(probe_results)

    # ---- 5. Clinical variable probes from final embeddings ----
    if evaluate_clinical_probes:
        train_clinical_embeddings = None
        if probe_train_loader is not None:
            if train_embeddings is not None:
                train_clinical_embeddings = train_embeddings
            else:
                train_clinical_embeddings, _, _ = extract_embeddings(
                    model, probe_train_loader, device
                )
        elif probe_train_loader is None:
            warnings.warn(
                "probe_train_loader is unavailable; clinical probe metrics are in-sample "
                "resubstitution scores on the test embeddings, not held-out linear-probe "
                "performance.",
                stacklevel=2,
            )
        results["clinical_probe_metrics"] = evaluate_clinical_linear_probes(
            embeddings,
            test_loader,
            projects,
            train_embeddings=train_clinical_embeddings,
            train_loader=probe_train_loader,
        )
    else:
        results["clinical_probe_metrics"] = {"status": "disabled"}

    # ---- 6. Return results and embeddings ----
    results['embeddings'] = embeddings  # Add embeddings to results dict
    return results
