import copy
import logging

import numpy as np
import torch

try:
    from captum.attr import IntegratedGradients
except ImportError:  # pragma: no cover - optional at collection time
    IntegratedGradients = None  # type: ignore[misc, assignment]

from chiomics.common.plots import plot_top_features
from chiomics.common.distributed import unwrap_model


logger = logging.getLogger(__name__)


def randomize_module_weights(module: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Return a deepcopy of ``module`` with trainable parameters re-initialized."""
    randomized = copy.deepcopy(module)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed))
    with torch.no_grad():
        for param in randomized.parameters():
            if not param.requires_grad:
                continue
            noise = torch.randn(param.shape, generator=rng, dtype=torch.float32)
            param.data.copy_(noise.to(device=param.device, dtype=param.dtype))
    return randomized


def _require_captum():
    if IntegratedGradients is None:
        raise ImportError(
            "captum is required for Integrated Gradients explainability. "
            "Install with: pip install captum"
        )
    return IntegratedGradients


def _ig_target_index(forward_fn, batch_inputs, y_batch, device):
    """Pick Captum target index(es) from model output shape.

    Binary/regression heads emit a single logit per sample ([B] or [B, 1]).
    Multiclass heads emit [B, C] and need the true class index per sample.
    """
    with torch.no_grad():
        outputs = forward_fn(*batch_inputs)
    if outputs.ndim == 1 or (outputs.ndim == 2 and outputs.shape[1] == 1):
        return 0
    return y_batch.argmax(dim=1).to(device)


def interpret(model, X, y, batch_size=16, n_steps=10, device="cuda"):
    from chiomics.learning.layers import compute_modality_presence

    IG = _require_captum()

    def forward_fn(*inputs):
        model.eval()
        feature_masks = []
        clean_inputs = []
        for xi in inputs:
            if not xi.is_floating_point():
                xi = xi.float()
            mask = (~torch.isnan(xi)).float()
            feature_masks.append(mask)
            clean_inputs.append(torch.nan_to_num(xi, nan=0.0))
        modality_presence = compute_modality_presence(feature_masks)
        return model.predict(
            clean_inputs,
            modality_presence=modality_presence,
            feature_masks=feature_masks,
        )

    ig = IG(forward_fn)

    # baselines now have shape [1, num_features] for broadcasting
    baselines = tuple(torch.zeros((1, x.size(1)), device=device) for x in X)
    N = X[0].size(0)
    attributions_all = []

    for start in range(0, N, batch_size):
        end = start + batch_size
        batch_inputs = tuple(x[start:end].to(device) for x in X)
        batch_targets = y[start:end]
        target = _ig_target_index(forward_fn, batch_inputs, batch_targets, device)

        attrs = ig.attribute(
            inputs=batch_inputs,
            baselines=baselines,
            target=target,
            n_steps=n_steps
        )

        attrs = tuple(a.detach().cpu() for a in attrs)
        attributions_all.append(attrs)

        torch.cuda.empty_cache()

    final_attrs = [torch.cat([batch[i] for batch in attributions_all], dim=0)
                   for i in range(len(X))]

    return final_attrs


def global_attribution_vector(attributions):
    """Concatenate per-modality mean-|IG| into one global ranking vector.

    Each modality tensor is ``[n_samples, n_features]``. Averaging absolute
    attributions over samples gives a global feature ranking.
    """
    pieces = []
    for attr in attributions:
        if not torch.is_tensor(attr):
            attr = torch.as_tensor(attr)
        if attr.ndim != 2 or attr.shape[1] == 0:
            continue
        attr = torch.nan_to_num(attr, nan=0.0, posinf=0.0, neginf=0.0)
        pieces.append(attr.abs().mean(dim=0).detach().cpu().numpy().astype(np.float64))
    if not pieces:
        return np.asarray([], dtype=np.float64)
    return np.concatenate(pieces, axis=0)


def explain_model(model, full_loader, aligned, device, run_id):
    from chiomics.learning.evaluate import get_underlying_dataset

    model = unwrap_model(model)

    # Read metadata from the underlying dataset.
    dataset = get_underlying_dataset(full_loader)
    omics_keys = dataset.omics_keys
    feature_names = dataset.feature_names

    # Build attribution inputs from the loader, not raw dataset tensors.
    # This preserves subset selection; NaNs are kept so masks can be inferred
    # in interpret()'s forward_fn (same semantics as preprocess_modalities).
    batched_omics = None
    batched_targets = []
    for batch in full_loader:
        *omics_batch, y_oh_batch, _ = batch
        if batched_omics is None:
            batched_omics = [[] for _ in omics_batch]
        for i, x in enumerate(omics_batch):
            batched_omics[i].append(x)
        batched_targets.append(y_oh_batch)

    if batched_omics is None or not batched_targets:
        logger.warning("Skipping explainability: loader produced no batches.")
        return None

    omics_tensors = [torch.cat(parts, dim=0) for parts in batched_omics]
    y_oh = torch.cat(batched_targets, dim=0)

    if y_oh.ndim != 2 or y_oh.shape[1] == 0:
        logger.warning(
            "Skipping explainability: invalid one-hot targets shape %s.",
            tuple(y_oh.shape),
        )
        return None

    # Get attributions in batches (OOM-safe)
    attributions = interpret(model, omics_tensors, y_oh,
                             batch_size=16, n_steps=10, device=device)

    # Plot top features
    for k, at, fname in zip(omics_keys, attributions,
                            [feature_names[k] for k in omics_keys]):
        labels, scores = top_features(at, fname)
        if not labels:
            logger.warning("Skipping top-feature plot for %s: no valid attribution scores.", k)
            continue
        plot_top_features(labels, scores, f"Top 20 {k} Features", run_id)

    ig_global = global_attribution_vector(attributions)
    out = {
        "ig_global_attribution": ig_global,
        "ig_n_features": int(ig_global.size),
    }

    # Sanity floor: IG on a weight-randomized copy of the same architecture.
    try:
        random_model = randomize_module_weights(model, seed=0)
        random_model.to(device)
        random_model.eval()
        random_attrs = interpret(
            random_model,
            omics_tensors,
            y_oh,
            batch_size=16,
            n_steps=10,
            device=device,
        )
        ig_random = global_attribution_vector(random_attrs)
        out["ig_global_attribution_random"] = ig_random
    except Exception as exc:  # noqa: BLE001
        logger.warning("Random-weight IG control failed (%s).", exc)

    return out


def top_features(attributions: torch.Tensor, feature_names=None, top_k=20):
    if attributions.ndim != 2 or attributions.shape[1] == 0:
        return [], np.array([], dtype=float)

    # Defensively replace invalid values so plots do not render empty bars.
    attributions = torch.nan_to_num(attributions, nan=0.0, posinf=0.0, neginf=0.0)

    # Mean absolute attribution across batch
    mean_attr = attributions.abs().mean(dim=0)

    k = min(top_k, mean_attr.numel())
    if k == 0:
        return [], np.array([], dtype=float)

    # Get top indices
    top_vals, top_idxs = torch.topk(mean_attr, k)
    # Feature labels
    if feature_names is None:
        labels = [f"Feature {i}" for i in top_idxs.tolist()]
    else:
        labels = [feature_names[i] for i in top_idxs.tolist()]
    return labels, top_vals.cpu().numpy()
