"""The benchmark's synthetic generator settings (``frozen_synth_generator.json``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from chiomics.data.synth_multimodal import SynthConfig

FROZEN_SYNTH_PATH = Path(__file__).resolve().parent / "frozen_synth_generator.json"


def load_frozen_synth_config(
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load ``frozen_synth_generator.json``."""
    cfg_path = Path(path) if path is not None else FROZEN_SYNTH_PATH
    with cfg_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def frozen_synth_metadata(*, path: Optional[Path] = None) -> Dict[str, Any]:
    """Generator settings recorded in stage manifests."""
    frozen = load_frozen_synth_config(path)
    return {
        "generator_version": frozen.get("generator_version"),
        "synergy_leakage": frozen.get("synergy_leakage"),
        "synergy_label_mode": frozen.get("synergy_label_mode"),
        "mixed_weights": frozen.get("mixed_weights"),
        "normalize_projections": frozen.get("normalize_projections"),
        "normalize_class_geometry": frozen.get("normalize_class_geometry"),
        "signal_scale_by_regime": frozen.get("signal_scale_by_regime"),
        "noise_scale_by_regime": frozen.get("noise_scale_by_regime"),
        "class_imbalance_policy": frozen.get("class_imbalance_policy"),
        "frozen_synth_path": str(path or FROZEN_SYNTH_PATH),
    }


def make_frozen_synth_config(
    *,
    regime: str,
    n_samples: int,
    seed: int,
    rho: float = 0.5,
    n_modalities: int = 2,
    n_features: Optional[int] = None,
    tier: str = "smoke",
    uninformative_modalities: Sequence[int] = (),
    noisy_modalities: Sequence[int] = (),
    path: Optional[Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> SynthConfig:
    """``SynthConfig`` with the frozen settings for ``regime``.

    The ``full`` tier uses ``n_features_full`` features, other tiers
    ``n_features_probe``, unless ``n_features`` is given.
    """
    frozen = load_frozen_synth_config(path)
    if regime not in frozen["signal_scale_by_regime"]:
        raise ValueError(
            f"Regime {regime!r} missing from frozen signal_scale_by_regime"
        )
    if n_features is None:
        n_features = int(
            frozen["n_features_full"]
            if tier == "full"
            else frozen["n_features_probe"]
        )
    mixed = frozen.get("mixed_weights", [0.45, 0.35, 0.25])
    kwargs: Dict[str, Any] = dict(
        n_samples=int(n_samples),
        n_modalities=int(n_modalities),
        n_features=int(n_features),
        n_classes=int(frozen.get("n_classes", 3)),
        regime=str(regime),
        rho=float(rho),
        seed=int(seed),
        generator_version=str(frozen["generator_version"]),
        signal_scale=float(frozen["signal_scale_by_regime"][regime]),
        noise_scale=float(frozen["noise_scale_by_regime"][regime]),
        synergy_leakage=float(frozen.get("synergy_leakage", 0.0)),
        synergy_label_mode=str(frozen.get("synergy_label_mode", "product_argmax")),
        mixed_weights=tuple(float(x) for x in mixed),
        normalize_projections=bool(frozen.get("normalize_projections", True)),
        normalize_class_geometry=bool(frozen.get("normalize_class_geometry", True)),
        class_imbalance=None,
        uninformative_modalities=tuple(int(i) for i in uninformative_modalities),
        noisy_modalities=tuple(int(i) for i in noisy_modalities),
    )
    if overrides:
        kwargs.update(dict(overrides))
    return SynthConfig(**kwargs)


def assert_matches_freeze(cfg: SynthConfig, *, path: Optional[Path] = None) -> None:
    """Raise ``AssertionError`` if ``cfg`` differs from the frozen settings of its regime."""
    frozen = load_frozen_synth_config(path)
    regime = cfg.regime
    checks = {
        "generator_version": (
            cfg.generator_version,
            frozen["generator_version"],
        ),
        "synergy_leakage": (float(cfg.synergy_leakage), float(frozen["synergy_leakage"])),
        "synergy_label_mode": (
            cfg.synergy_label_mode,
            frozen["synergy_label_mode"],
        ),
        "normalize_projections": (
            bool(cfg.normalize_projections),
            bool(frozen["normalize_projections"]),
        ),
        "normalize_class_geometry": (
            bool(cfg.normalize_class_geometry),
            bool(frozen["normalize_class_geometry"]),
        ),
        "signal_scale": (
            float(cfg.signal_scale),
            float(frozen["signal_scale_by_regime"][regime]),
        ),
        "noise_scale": (
            float(cfg.noise_scale),
            float(frozen["noise_scale_by_regime"][regime]),
        ),
        "mixed_weights": (
            tuple(float(x) for x in cfg.mixed_weights),
            tuple(float(x) for x in frozen["mixed_weights"]),
        ),
    }
    for name, (got, expected) in checks.items():
        if got != expected:
            raise AssertionError(
                f"Frozen synth drift on {name}: got {got!r}, expected {expected!r}"
            )
