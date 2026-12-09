import os
from typing import List, Union, Optional
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import umap
from sklearn.preprocessing import LabelEncoder
import numpy as np
import warnings

from .constants import PLOT_DIR


def plot_all_curves(loss_dict, prefix, run_id):
    for key, values in loss_dict.items():
        if not values:
            continue

        first_step = values[0]

        # Handle nested list-of-list-of-list metrics (e.g., ind_kl_per_dim)
        # Shape expected: epochs x omics x latent_dims
        if isinstance(first_step, list) and first_step and isinstance(first_step[0], list):
            for omic_idx in range(len(first_step)):
                latent_dims = len(first_step[omic_idx])
                for latent_idx in range(latent_dims):
                    per_latent_vals = [
                        float(step[omic_idx][latent_idx])
                        for step in values
                    ]
                    plot_curve(
                        values=per_latent_vals,
                        filename=f"{prefix}_{key}_omic{omic_idx}_z{latent_idx}",
                        run_id=run_id,
                        title=f"{prefix} {key} [omic={omic_idx}, z={latent_idx}]",
                        xlabel="Epoch",
                        ylabel=key,
                    )
            continue

        # Handle list-of-lists (e.g., per-omic metrics)
        if isinstance(first_step, list):
            for i in range(len(first_step)):
                per_dim_vals = [float(step[i]) for step in values]
                plot_curve(
                    values=per_dim_vals,
                    filename=f"{prefix}_{key}_{i}",
                    run_id = run_id,
                    title=f"{prefix} {key} [{i}]",
                    xlabel="Epoch",
                    ylabel=key,
                )
        else:
            # Standard 1D list
            plot_curve(
                values=[float(v) for v in values],
                filename=f"{prefix}_{key}",
                run_id = run_id,
                title=f"{prefix} {key}",
                xlabel="Epoch",
                ylabel=key,
            )


def plot_curve(
    values: List[Union[int, float]],
    filename: str,
    title: str,
    run_id: str,
    xlabel: str = 'Iterations',
    ylabel: Optional[str] = None,
    fmt: str = 'pdf',
    dpi: int = 300
) -> None:
    """
    Plot a curve of values over iterations.

    Args:
        values: List of numeric values to plot
        filename: Output filename (without extension)
        title: Plot title
        xlabel: Label for x-axis
        ylabel: Label for y-axis (defaults to title if None)
        fmt: File format (pdf, png, svg, etc.)
        dpi: Resolution for raster formats
    """
    fig, ax = plt.subplots()
    ax.plot(values)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel if ylabel is not None else title)
    ax.set_title(title)
    fig.tight_layout()
    run_dir = os.path.join(PLOT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    fig.savefig(os.path.join(run_dir, f"{filename}.{fmt}"), dpi=dpi)
    plt.close(fig)


def plot_top_features(
    labels: List[str],
    scores: List[Union[int, float]],
    title: str,
    run_id: int,
    xlabel: str = "Mean Attribution Score",
    fmt: str = 'pdf',
    dpi: int = 300
) -> None:
    """
    Plot horizontal bar chart of feature importance scores.
    
    Args:
        labels: Feature names
        scores: Feature importance scores
        title: Plot title
        xlabel: Label for x-axis
        fmt: File format (pdf, png, svg, etc.)
        dpi: Resolution for raster formats
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(range(len(scores)), scores)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()
    filename = title.lower().replace(" ", "_")
    run_dir = os.path.join(PLOT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    fig.savefig(os.path.join(run_dir, f"{filename}.{fmt}"), dpi=dpi)
    plt.close(fig)


def plot_umap(
    embeddings: np.ndarray,
    labels: List[str],
    run_id: str,
    title: str,
    filename: str = "umap",
    fit_embeddings: Optional[np.ndarray] = None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
    fmt: str = 'pdf',
    dpi: int = 300
) -> None:
    """
    Create UMAP visualization of embeddings colored by labels.

    Args:
        embeddings: Array of shape (n_samples, n_features)
        labels: List of labels for each sample
        filename: Output filename (without extension)
        title: Plot title
        fit_embeddings: Optional embeddings used only to fit UMAP before transforming ``embeddings``
        n_neighbors: UMAP n_neighbors parameter
        min_dist: UMAP min_dist parameter
        random_state: Random seed for reproducibility
        fmt: File format (pdf, png, svg, etc.)
        dpi: Resolution for raster formats
    """
    # Ensure embeddings is a numpy array with numeric dtype
    embeddings = np.asarray(embeddings, dtype=float)

    # If there are NaNs, warn and replace with zeros (consistent with training input handling)
    if np.isnan(embeddings).any():
        warnings.warn("Embeddings contain NaNs; replacing NaNs with 0.0 for UMAP...")
        embeddings = np.nan_to_num(embeddings, nan=0.0)

    fit_source = embeddings
    if fit_embeddings is not None:
        fit_source = np.asarray(fit_embeddings, dtype=float)
        if np.isnan(fit_source).any():
            warnings.warn("fit_embeddings contain NaNs; replacing NaNs with 0.0 for UMAP fit...")
            fit_source = np.nan_to_num(fit_source, nan=0.0)

    # Adjust n_neighbors if fit set is small to avoid UMAP errors
    n_samples_fit = fit_source.shape[0]
    if n_neighbors >= n_samples_fit:
        adj = max(2, n_samples_fit - 1)
        warnings.warn(f"n_neighbors ({n_neighbors}) >= n_fit_samples ({n_samples_fit}); using n_neighbors={adj} instead for UMAP.")
        n_neighbors = adj

    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_jobs=1, random_state=random_state)
    reducer.fit(fit_source)
    embedding = reducer.transform(embeddings)

    label_encoder = LabelEncoder()
    numeric_labels = label_encoder.fit_transform(labels)

    fig, ax = plt.subplots(figsize=(8, 6))

    unique_labels = label_encoder.classes_

    # Build a larger categorical palette by combining matplotlib tab palettes
    color_bank = np.vstack([
        plt.cm.get_cmap("tab20")(np.linspace(0, 1, 20)),
        plt.cm.get_cmap("tab20b")(np.linspace(0, 1, 20)),
        plt.cm.get_cmap("tab20c")(np.linspace(0, 1, 20)),
    ])

    markers = ["o", "s", "^", "v", "D", "P", "X", "*", "<", ">"]

    handles = []
    for class_idx, class_label in enumerate(unique_labels):
        class_mask = numeric_labels == class_idx
        color = color_bank[class_idx % len(color_bank)]
        marker = markers[(class_idx // len(color_bank)) % len(markers)]

        ax.scatter(
            embedding[class_mask, 0],
            embedding[class_mask, 1],
            c=[color],
            marker=marker,
            s=12,
            alpha=0.75,
            linewidths=0,
        )

        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="",
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=6,
                label=str(class_label),
            )
        )

    ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc='upper left', title='Cancer Type')

    # ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    run_dir = os.path.join(PLOT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    fig.savefig(os.path.join(run_dir, f"{filename}.{fmt}"), dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_attention_heatmap(
    attention: np.ndarray,
    run_id: str,
    title: str,
    filename: str,
    x_labels: Optional[List[str]] = None,
    y_labels: Optional[List[str]] = None,
    fmt: str = 'pdf',
    dpi: int = 300,
    cmap: str = 'viridis',
) -> None:
    """Save a heatmap for attention-like matrices or vectors."""
    attn = np.asarray(attention, dtype=float)
    if attn.ndim == 1:
        attn = attn[None, :]
    if attn.ndim != 2:
        raise ValueError(f"Expected 1D or 2D attention array, got shape {attn.shape}")

    fig_w = max(6, min(14, 0.6 * attn.shape[1] + 2))
    fig_h = max(3, min(12, 0.6 * attn.shape[0] + 2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    image = ax.imshow(attn, cmap=cmap, aspect='auto', interpolation='nearest')

    if x_labels is not None and len(x_labels) == attn.shape[1]:
        ax.set_xticks(np.arange(attn.shape[1]))
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
    else:
        ax.set_xticks(np.arange(attn.shape[1]))

    if y_labels is not None and len(y_labels) == attn.shape[0]:
        ax.set_yticks(np.arange(attn.shape[0]))
        ax.set_yticklabels(y_labels)
    else:
        ax.set_yticks(np.arange(attn.shape[0]))

    ax.set_xlabel("Key")
    ax.set_ylabel("Query")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    run_dir = os.path.join(PLOT_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    fig.savefig(os.path.join(run_dir, f"{filename}.{fmt}"), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
