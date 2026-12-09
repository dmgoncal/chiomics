"""Controlled synthetic multi-omics generator for fusion benchmarks.

Information regimes
-------------------
- redundant: modalities encode the same predictive signal
- unique: each modality carries a distinct additive signal
- synergistic: phenotype depends on a cross-modal interaction
- mixed: combination of the above

Generator versions
------------------
- ``v1_stock`` (default):

      x_m = W_m [sqrt(rho) z_shared + sqrt(1-rho) z_m + s_m] + noise

  In the synergistic regime ``s_m`` reuses the same private factors ``z_m``
  that also enter the background term, so raising ``rho`` attenuates the
  recoverable synergistic amplitude (private factors appear with coefficient
  ``sqrt(1-rho) + signal_scale``).

- ``v2_task_separated``: background and task latents are separated

      x_m = W_m [sqrt(rho) z_shared + sqrt(1-rho) b_m + t_m] + noise

  where ``b_m`` is non-predictive private background and ``t_m`` carries
  task information (including synergistic private factors). ``rho`` then
  controls background sharing without erasing or double-counting task
  factors.

Settings
--------
- ``synergy_leakage``: unimodal class-template coefficient in synergistic
  ``s_m`` (stock default 0.05).
- ``synergy_label_mode``: ``product_argmax`` (stock) or ``modular_sum``
  (categorical factors with ``y=(a+b) mod K``).
- ``mixed_weights``: ``(redundant, unique, synergy)`` coefficients.
- ``normalize_projections``: rescale each ``W_m`` to fixed Frobenius norm.
- ``normalize_class_geometry``: fix class-mean pairwise geometry (random
  orientation only), reducing seed-to-seed SNR jitter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REGIMES = ("redundant", "unique", "synergistic", "mixed")
GENERATOR_VERSIONS = ("v1_stock", "v2_task_separated")
SYNERGY_LABEL_MODES = ("product_argmax", "modular_sum")
DEFAULT_GENERATOR_VERSION = "v1_stock"
DEFAULT_MIXED_WEIGHTS = (0.45, 0.35, 0.25)


@dataclass(frozen=True)
class SynthConfig:
    n_samples: int = 500
    n_modalities: int = 3
    n_features: int = 64
    n_classes: int = 3
    regime: str = "synergistic"
    rho: float = 0.5
    noise_scale: float = 0.5
    signal_scale: float = 1.0
    uninformative_modalities: Tuple[int, ...] = ()
    noisy_modalities: Tuple[int, ...] = ()
    noisy_scale: float = 3.0
    class_imbalance: Optional[Tuple[float, ...]] = None
    seed: int = 0
    generator_version: str = DEFAULT_GENERATOR_VERSION
    # Calibration / regime-control knobs (stock defaults keep prior behaviour).
    synergy_leakage: float = 0.05
    synergy_label_mode: str = "product_argmax"
    mixed_weights: Tuple[float, float, float] = DEFAULT_MIXED_WEIGHTS
    normalize_projections: bool = False
    normalize_class_geometry: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["uninformative_modalities"] = list(self.uninformative_modalities)
        d["noisy_modalities"] = list(self.noisy_modalities)
        d["mixed_weights"] = list(self.mixed_weights)
        if self.class_imbalance is not None:
            d["class_imbalance"] = list(self.class_imbalance)
        return d


@dataclass
class SynthDataset:
    omics: Dict[str, pd.DataFrame]
    y: pd.Series
    config: SynthConfig
    z_shared: np.ndarray
    z_unique: List[np.ndarray]
    meta: Dict[str, Any]
    class_means: Optional[np.ndarray] = None
    z_background: Optional[List[np.ndarray]] = None
    predictive_latents: Optional[List[np.ndarray]] = None
    synergy_factors: Optional[Tuple[np.ndarray, np.ndarray]] = None


def _class_probs(n_classes: int, imbalance: Optional[Sequence[float]]) -> np.ndarray:
    if imbalance is None:
        return np.ones(n_classes) / n_classes
    p = np.asarray(imbalance, dtype=float)
    if p.shape != (n_classes,):
        raise ValueError(f"class_imbalance must have length {n_classes}, got {p.shape}")
    if np.any(p <= 0):
        raise ValueError("class_imbalance probabilities must be positive")
    return p / p.sum()


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _normalize_projection(w: np.ndarray) -> np.ndarray:
    """Fix Frobenius norm to sqrt(k*d) so E[||W||_F^2]=k*d under N(0,1)."""
    k, d = w.shape
    target = float(np.sqrt(k * d))
    fro = float(np.linalg.norm(w))
    if fro < 1e-12:
        return w
    return w * (target / fro)


def _normalized_class_means(rng: np.random.Generator, n_classes: int, scale: float) -> np.ndarray:
    """Class means with fixed geometry and a random orthonormal orientation.

    Uses scaled standard-basis vertices in ``R^{n_classes}``, then applies a
    random orthogonal transform. Pairwise distances are identical across seeds.
    """
    k = int(n_classes)
    base = np.eye(k, dtype=float) * float(scale)
    # Random orientation via QR of a Gaussian matrix.
    q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    # Ensure det(Q)=+1 to avoid reflection jitter in signed volumes.
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return base @ q.T


def _predictive_latents(
    *,
    regime: str,
    y: np.ndarray,
    class_means: np.ndarray,
    z_unique: Sequence[np.ndarray],
    modality_index: int,
    n_modalities: int,
    signal_scale: float,
    synergy_leakage: float,
    mixed_weights: Tuple[float, float, float],
    synergy_label_mode: str,
    synergy_factors: Optional[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Regime-specific predictive component ``s_m`` / ``t_m`` in latent space."""
    n, k = z_unique[0].shape
    scale = float(signal_scale)
    class_sig = class_means[y]  # (n, k)

    if regime == "redundant":
        return class_sig * scale

    if regime == "unique":
        pred = np.zeros((n, k), dtype=float)
        axis = modality_index % k
        pred[:, axis] = class_sig[:, axis] * scale
        return pred

    if regime == "synergistic":
        pred = float(synergy_leakage) * class_sig * scale
        if synergy_label_mode == "modular_sum":
            assert synergy_factors is not None
            a, b = synergy_factors
            # One-hot factor encodings in the first n_classes latent axes.
            if modality_index == 0:
                oh = np.zeros((n, k), dtype=float)
                oh[np.arange(n), a] = scale
                pred = pred + oh
            elif modality_index == 1:
                oh = np.zeros((n, k), dtype=float)
                oh[np.arange(n), b] = scale
                pred = pred + oh
            return pred
        # product_argmax: expose continuous private factors used in the product.
        if modality_index < min(2, n_modalities):
            pred = pred + z_unique[modality_index] * scale
        return pred

    # mixed: redundant + unique + synergistic interaction views
    w_red, w_uniq, w_syn = (float(x) for x in mixed_weights)
    pred = w_red * class_sig * scale
    axis = modality_index % k
    pred[:, axis] = pred[:, axis] + w_uniq * class_sig[:, axis] * scale
    if modality_index < min(2, n_modalities) and w_syn != 0.0:
        if modality_index == 0:
            pred = pred + w_syn * z_unique[0] * scale
        else:
            partner = class_sig / np.clip(np.abs(z_unique[0]), 0.5, None)
            pred = pred + w_syn * partner * scale
    return pred


def generate_synth_multimodal(cfg: SynthConfig) -> SynthDataset:
    """Generate a synthetic multi-omics classification dataset."""
    if cfg.regime not in REGIMES:
        raise ValueError(f"Unknown regime {cfg.regime!r}; expected one of {REGIMES}")
    if not (0.0 <= float(cfg.rho) <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {cfg.rho}")
    version = str(cfg.generator_version)
    if version not in GENERATOR_VERSIONS:
        raise ValueError(
            f"Unknown generator_version {version!r}; expected one of {GENERATOR_VERSIONS}"
        )
    if cfg.synergy_label_mode not in SYNERGY_LABEL_MODES:
        raise ValueError(
            f"Unknown synergy_label_mode {cfg.synergy_label_mode!r}; "
            f"expected one of {SYNERGY_LABEL_MODES}"
        )
    if len(cfg.mixed_weights) != 3:
        raise ValueError("mixed_weights must be a length-3 (redundant, unique, synergy) tuple")
    if float(cfg.synergy_leakage) < 0:
        raise ValueError("synergy_leakage must be >= 0")

    # Synergistic labels are constructed from cross-modal factors; arbitrary
    # marginal imbalance is not supported without breaking purity / semantics.
    if cfg.regime == "synergistic" and cfg.class_imbalance is not None:
        raise ValueError(
            "class_imbalance is unsupported for regime='synergistic' in the "
            "frozen benchmark. Product-argmax labels inherit margins from the "
            "continuous factor law; a modular construction can in principle "
            "support arbitrary P(Y) via Y ~ P, A ~ Uniform, B=(Y-A) mod K "
            "(keeping A⊥Y and B⊥Y, with A⧸̸⊥B when Y is imbalanced), but that "
            "mechanism is not implemented here. Use a non-synergistic regime, "
            "or omit class_imbalance."
        )

    rng = np.random.default_rng(int(cfg.seed))
    n, m, d, k = cfg.n_samples, cfg.n_modalities, cfg.n_features, cfg.n_classes
    rho = float(cfg.rho)

    probs = _class_probs(k, cfg.class_imbalance)
    y = rng.choice(k, size=n, p=probs)

    # Latent factors (non-predictive shared / private structure controlled by rho)
    z_shared = rng.normal(size=(n, k))
    z_unique = [rng.normal(size=(n, k)) for _ in range(m)]

    # Class-conditional signal templates in latent space
    if cfg.normalize_class_geometry:
        class_means = _normalized_class_means(rng, k, cfg.signal_scale)
    else:
        class_means = rng.normal(scale=cfg.signal_scale, size=(k, k))

    synergy_factors: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # Synergistic: Y from cross-modal interaction of private factors / categoricals.
    if cfg.regime == "synergistic":
        if cfg.synergy_label_mode == "modular_sum":
            a = rng.integers(0, k, size=n)
            b = rng.integers(0, k, size=n)
            y = (a + b) % k
            synergy_factors = (a.astype(int), b.astype(int))
            # Decoy class template for optional leakage only.
            if cfg.normalize_class_geometry:
                class_means = _normalized_class_means(rng, k, cfg.signal_scale)
            else:
                class_means = rng.normal(scale=cfg.signal_scale, size=(k, k))
        else:
            interact = z_unique[0] * z_unique[1 % m]
            scores = interact * cfg.signal_scale
            y = _softmax(scores).argmax(axis=1)
            if cfg.normalize_class_geometry:
                class_means = _normalized_class_means(rng, k, cfg.signal_scale)
            else:
                class_means = rng.normal(scale=cfg.signal_scale, size=(k, k))

    # Task-separated worlds: independent, non-predictive background factors.
    z_background: Optional[List[np.ndarray]]
    if version == "v2_task_separated":
        z_background = [rng.normal(size=(n, k)) for _ in range(m)]
    else:
        z_background = None

    omics: Dict[str, pd.DataFrame] = {}
    predictive: List[np.ndarray] = []
    projection_norms: List[float] = []
    index = pd.Index([f"synth_{i:05d}" for i in range(n)], name="sample_id")
    for i in range(m):
        if version == "v2_task_separated":
            assert z_background is not None
            struct = np.sqrt(rho) * z_shared + np.sqrt(1.0 - rho) * z_background[i]
        else:
            struct = np.sqrt(rho) * z_shared + np.sqrt(1.0 - rho) * z_unique[i]
        pred = _predictive_latents(
            regime=cfg.regime,
            y=y,
            class_means=class_means,
            z_unique=z_unique,
            modality_index=i,
            n_modalities=m,
            signal_scale=cfg.signal_scale,
            synergy_leakage=cfg.synergy_leakage,
            mixed_weights=cfg.mixed_weights,
            synergy_label_mode=cfg.synergy_label_mode,
            synergy_factors=synergy_factors,
        )
        predictive.append(pred)
        w = rng.normal(size=(k, d))
        if cfg.normalize_projections:
            w = _normalize_projection(w)
        projection_norms.append(float(np.linalg.norm(w)))
        signal = (struct + pred) @ w

        if i in cfg.uninformative_modalities:
            # Negative control A: replace with independent isotropic Gaussian.
            signal = rng.normal(size=(n, d))
        noise = rng.normal(scale=cfg.noise_scale, size=(n, d))
        if i in cfg.noisy_modalities:
            noise = rng.normal(scale=cfg.noisy_scale, size=(n, d))
        x = signal + noise
        cols = [f"m{i}_f{j}" for j in range(d)]
        omics[f"omic_{i}"] = pd.DataFrame(x, index=index, columns=cols)

    y_series = pd.Series(y.astype(int), index=index, name="y")
    meta = {
        "regime": cfg.regime,
        "rho": cfg.rho,
        "n_samples": n,
        "n_modalities": m,
        "n_features": d,
        "n_classes": int(pd.Series(y).nunique()),
        "class_counts": y_series.value_counts().sort_index().to_dict(),
        "generator_version": version,
        "projection_fro_norms": projection_norms,
        "latent_dim": k,
        "class_imbalance_applied": bool(
            cfg.class_imbalance is not None and cfg.regime != "synergistic"
        ),
        "synergy_leakage": float(cfg.synergy_leakage),
        "synergy_label_mode": cfg.synergy_label_mode,
        "mixed_weights": list(cfg.mixed_weights),
        "normalize_projections": bool(cfg.normalize_projections),
        "normalize_class_geometry": bool(cfg.normalize_class_geometry),
    }
    return SynthDataset(
        omics=omics,
        y=y_series,
        config=cfg,
        z_shared=z_shared,
        z_unique=z_unique,
        meta=meta,
        class_means=class_means,
        z_background=z_background,
        predictive_latents=predictive,
        synergy_factors=synergy_factors,
    )


# Recommended frozen benchmark settings (post-calibration). See
# ``generator_calibration_report.md`` for the empirical justification.
FROZEN_GENERATOR_RECOMMENDATION: Dict[str, Any] = {
    "generator_version": "v2_task_separated",
    "n_features": 32,
    "n_classes": 3,
    # Regime-aware defaults used by the fusion benchmark wrapper.
    "noise_scale_by_regime": {
        "redundant": 0.50,
        "unique": 0.50,
        "synergistic": 0.25,
        "mixed": 0.45,
    },
    "signal_scale_by_regime": {
        "redundant": 1.0,
        "unique": 1.0,
        "synergistic": 3.0,
        "mixed": 1.2,
    },
    "noise_scale": 0.25,
    "signal_scale": 3.0,
    "synergy_leakage": 0.0,
    "synergy_label_mode": "modular_sum",
    "mixed_weights": (0.45, 0.35, 0.25),
    "normalize_projections": True,
    "normalize_class_geometry": True,
    "class_imbalance": None,
    "notes": (
        "Task-separated background, normalized W and class geometry; synergy is "
        "modular_sum (signal 3.0, noise 0.25), product_argmax is a variant. "
        "class_imbalance is not supported with synergy."
    ),
}
