"""Framework ablations: arm registry, protocol and fold runner.

Every arm is the base recipe (``frozen_config.json``) plus the minimal overrides
declared in ``ARMS``.
Data: PanCancer Atlas, six assays, complete cases, molecular subtype; each
cohort is analysed separately. Training goes through ``run_deep_fold``
(no forked training loop).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from experiments.common.results import tidy_row
from experiments.common.runner import build_deep_args, run_deep_fold
from chiomics.data.pancan import load_pancan_aligned
from chiomics.data.subtypes import MOLECULAR_SUBTYPE_ENDPOINT

logger = logging.getLogger(__name__)

PAPER = "framework_ablations"
PROTOCOL_VERSION = "r1_ablation_v2"
ENDPOINT = MOLECULAR_SUBTYPE_ENDPOINT
FUSION = "concat"
ASSAYS: Tuple[str, ...] = ("rnaseq", "scnv", "methylation", "mutation", "mirna", "rppa")
MULTI_REGIME = "all"

FULL_COHORTS: Tuple[str, ...] = ("brca", "ucec", "stad", "sarc")
FULL_SEEDS: Tuple[int, ...] = (501, 502, 503, 504, 505)
FULL_FOLDS = 5
FULL_MAX_FEATURES = 8000
MODEL_SEED = 42

SMOKE_COHORTS: Tuple[str, ...] = ("brca",)
SMOKE_SEEDS: Tuple[int, ...] = (501,)
SMOKE_FOLDS = 2  # protocol uses 2 folds; only fold 0 is trained
SMOKE_EPOCHS = 3
SMOKE_MAX_FEATURES = 128

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FROZEN_CONFIG_PATH = HERE / "frozen_config.json"
ANALYSIS_CONFIG_PATH = HERE / "analysis_config.json"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "ablations"

# Unsupervised arms: no head, no label-based early stopping or selection
# (mirrors the leakage guard in ``run_single_fold``).
UNSUPERVISED: Dict[str, Any] = {
    "classification": False,
    "evaluate_head": False,
    "cls_loss_weight": 0.0,
    "contrastive_loss_weight": 0.0,
    "early_stop_metric": "val_recon",
    "selection_metric": "composite_loss",
}


@dataclass(frozen=True)
class Arm:
    id: str
    group: str
    name: str
    question: str
    overrides: Mapping[str, Any] = field(default_factory=dict)
    unimodal: bool = False
    curves: bool = False


# Order matters: the first arm with a given resolved config is canonical and
# later identical arms become aliases (BASE first, so L5 -> BASE).
ARMS: Tuple[Arm, ...] = (
    Arm("BASE", "base", "base_recipe", "Framework default recipe (reference)."),
    # --- A. Development ladder (one change per step, in build order) ---
    Arm(
        "L0", "ladder", "unimodal_ae",
        "What does each omic carry on its own (deterministic AE per assay)?",
        {**UNSUPERVISED, "variational": False, "denoising": False},
        unimodal=True,
    ),
    Arm(
        "L1", "ladder", "unimodal_vae",
        "Does a variational latent keep the information of a plain AE?",
        {**UNSUPERVISED, "denoising": False},
        unimodal=True,
    ),
    Arm(
        "L2", "ladder", "joint_vae_concat",
        "Does intermediate fusion (latent concatenation) beat the best single omic?",
        {**UNSUPERVISED, "denoising": False},
        curves=True,
    ),
    Arm(
        "L3", "ladder", "plus_supervision",
        "Does a joint supervised head improve the latent?",
        {"denoising": False, "cls_warmup_epochs": 0},
    ),
    Arm(
        "L4", "ladder", "plus_cls_warmup",
        "Does delaying supervision for a few epochs help?",
        {"denoising": False},
    ),
    Arm("L5", "ladder", "plus_denoising", "Does input denoising help? (= base)", {}),
    # --- Collapse branch ---
    # C0 is L2 with the KL summed over latent dimensions and not divided by the
    # omic's feature count. C1-C3 apply the usual remedies on top of C0; C0 vs L2
    # is per-feature ELBO scaling, the framework's choice.
    Arm(
        "C0", "collapse", "summed_kl",
        "Does the summed (unnormalized) KL collapse the joint latent?",
        {**UNSUPERVISED, "denoising": False, "kl_normalization": "sum"},
        curves=True,
    ),
    Arm(
        "C1", "collapse", "kl_warmup",
        "Does KL warmup prevent posterior collapse?",
        {**UNSUPERVISED, "denoising": False, "kl_normalization": "sum",
         "divergence_warmup_epochs": 10},
        curves=True,
    ),
    Arm(
        "C2", "collapse", "free_bits",
        "Do free bits keep latent units active?",
        {**UNSUPERVISED, "denoising": False, "kl_normalization": "sum",
         "kl_free_bits": 0.1},
        curves=True,
    ),
    Arm(
        "C3", "collapse", "mmd",
        "Does MMD avoid the collapse KL suffers from?",
        {**UNSUPERVISED, "denoising": False, "kl_normalization": "sum",
         "divergence_mode": "mmd"},
        curves=True,
    ),
    # --- B. Knock-outs (base minus one mechanism) ---
    Arm("K1", "knockout", "minus_variational", "Is the variational latent needed?",
        {"variational": False}),
    Arm("K2", "knockout", "minus_reconstruction",
        "Does autoencoding earn its place over a supervised multi-input network?",
        {"recon_loss_weight": 0.0}),
    Arm("K3", "knockout", "minus_supervision", "What does supervision add to the latent?",
        dict(UNSUPERVISED)),
    Arm("K4", "knockout", "minus_denoising", "Is input denoising needed?",
        {"denoising": False}),
    Arm("K5", "knockout", "minus_cls_warmup", "Is the classification warmup needed?",
        {"cls_warmup_epochs": 0}),
    # --- C. Knock-ins (offered by the framework, unused by the base) ---
    # A 5-epoch warmup equals the early-stopping warmup, so I1 shares the
    # selection gate of every other supervised arm.
    Arm("I1", "knockin", "plus_kl_warmup", "Would KL warmup help the base?",
        {"divergence_warmup_epochs": 5}),
    Arm("I2", "knockin", "plus_free_bits", "Would free bits help the base?",
        {"kl_free_bits": 0.1}),
    Arm("I3", "knockin", "mmd_divergence", "Would MMD instead of KL help the base?",
        {"divergence_mode": "mmd"}),
    Arm("I4a", "knockin", "plus_contrastive_0.1", "Supervised contrastive loss, weight 0.1",
        {"contrastive_loss_weight": 0.1}),
    Arm("I4b", "knockin", "plus_contrastive_0.3", "Supervised contrastive loss, weight 0.3",
        {"contrastive_loss_weight": 0.3}),
    Arm("I5a", "knockin", "beta_0.01", "Weaker KL weight (beta = 0.01)",
        {"divergence_target_weight": 0.01}),
    Arm("I5b", "knockin", "beta_1.0", "Stronger KL weight (beta = 1.0)",
        {"divergence_target_weight": 1.0}),
    # --- D. Automatic architecture rule (one knob at a time) ---
    Arm("A1", "architecture", "latent_64", "Smaller latent", {"latent": 64}),
    Arm("A2", "architecture", "latent_256", "Larger latent", {"latent": 256}),
    Arm("A3", "architecture", "reduction_0.5", "Faster width reduction", {"reduction": 0.5}),
    Arm("A4", "architecture", "reduction_0.9", "Slower width reduction", {"reduction": 0.9}),
    Arm("A5", "architecture", "bottleneck_512", "Narrower first/last layer cap",
        {"constant_bottleneck": 512}),
    Arm("A6", "architecture", "asymmetry_2", "Lighter decoder than encoder",
        {"asymmetry_factor": 2}),
)

GROUPS: Tuple[str, ...] = ("base", "ladder", "collapse", "knockout", "knockin", "architecture")

# Pre-specified contrasts: (arm, reference, sign, family).
# effect = sign * (arm - reference), so a positive effect always means "the
# mechanism (or step) helps". Knock-outs use sign -1 (base minus arm).
CONTRASTS: Tuple[Tuple[str, str, int, str], ...] = (
    ("L2", "L0_best", +1, "ladder"),
    ("L2", "L1_best", +1, "ladder"),
    ("L3", "L2", +1, "ladder"),
    ("L4", "L3", +1, "ladder"),
    ("L5", "L4", +1, "ladder"),
    ("L2", "C0", +1, "collapse"),  # per-feature KL scaling
    ("C1", "C0", +1, "collapse"),
    ("C2", "C0", +1, "collapse"),
    ("C3", "C0", +1, "collapse"),
    ("K1", "BASE", -1, "knockout"),
    ("K2", "BASE", -1, "knockout"),
    ("K3", "BASE", -1, "knockout"),
    ("K4", "BASE", -1, "knockout"),
    ("K5", "BASE", -1, "knockout"),
    ("I1", "BASE", +1, "knockin"),
    ("I2", "BASE", +1, "knockin"),
    ("I3", "BASE", +1, "knockin"),
    ("I4a", "BASE", +1, "knockin"),
    ("I4b", "BASE", +1, "knockin"),
    ("I5a", "BASE", +1, "knockin"),
    ("I5b", "BASE", +1, "knockin"),
    ("A1", "BASE", +1, "architecture"),
    ("A2", "BASE", +1, "architecture"),
    ("A3", "BASE", +1, "architecture"),
    ("A4", "BASE", +1, "architecture"),
    ("A5", "BASE", +1, "architecture"),
    ("A6", "BASE", +1, "architecture"),
)


# ---------------------------------------------------------------------------
# Config resolution, dedup and protocol hash
# ---------------------------------------------------------------------------
def load_frozen_config(path: Path = FROZEN_CONFIG_PATH) -> Dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg.pop("notes", None)
    return cfg


def load_analysis_config(path: Path = ANALYSIS_CONFIG_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def arm_by_id(arm_id: str) -> Arm:
    for arm in ARMS:
        if arm.id == arm_id:
            return arm
    raise KeyError(f"Unknown arm {arm_id!r}")


def resolve_arm_config(arm: Arm, base: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    cfg = dict(base if base is not None else load_frozen_config())
    cfg.update(dict(arm.overrides))
    return cfg


def _hash_payload(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def arm_config_hash(arm: Arm, base: Optional[Mapping[str, Any]] = None) -> str:
    return _hash_payload({"cfg": resolve_arm_config(arm, base), "unimodal": arm.unimodal})


def arm_aliases(base: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    """Map every arm id to its canonical arm id (itself unless a duplicate)."""
    seen: Dict[str, str] = {}
    out: Dict[str, str] = {}
    for arm in ARMS:
        h = arm_config_hash(arm, base)
        out[arm.id] = seen.setdefault(h, arm.id)
    return out


def canonical_arms(arm_ids: Optional[Sequence[str]] = None) -> List[Arm]:
    """Arms to train (duplicates removed), optionally restricted to *arm_ids*."""
    aliases = arm_aliases()
    wanted = None if not arm_ids else {aliases[arm_by_id(a).id] for a in arm_ids}
    out = []
    for arm in ARMS:
        if aliases[arm.id] != arm.id:
            continue
        if wanted is not None and arm.id not in wanted:
            continue
        out.append(arm)
    return out


def protocol_hash() -> str:
    """Hash of everything that defines the protocol (not tier/device/paths)."""
    analysis = load_analysis_config()
    payload = {
        "version": PROTOCOL_VERSION,
        "frozen": load_frozen_config(),
        "arms": [
            {"id": a.id, "overrides": dict(a.overrides), "unimodal": a.unimodal}
            for a in ARMS
        ],
        "contrasts": [list(c) for c in CONTRASTS],
        "analysis": {
            k: analysis.get(k)
            for k in ("primary_metric", "alpha", "equivalence_margin", "partition_seeds")
        },
    }
    return _hash_payload(payload)


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    tier: str
    out_dir: Path
    device: str
    cohorts: List[str]
    seeds: List[int]
    n_folds: int
    folds_to_run: List[int]
    arms: List[str]
    max_features_per_omic: int
    epochs: Optional[int] = None
    force: bool = False
    run_baselines: bool = True

    @property
    def stage_out(self) -> Path:
        return Path(self.out_dir) / self.tier


def default_run_config(tier: str, **overrides: Any) -> RunConfig:
    smoke = tier == "smoke"
    n_folds = SMOKE_FOLDS if smoke else FULL_FOLDS
    cfg = RunConfig(
        tier=tier,
        out_dir=DEFAULT_OUT_DIR,
        device="cuda",
        cohorts=list(SMOKE_COHORTS if smoke else FULL_COHORTS),
        seeds=list(SMOKE_SEEDS if smoke else FULL_SEEDS),
        n_folds=n_folds,
        folds_to_run=[0] if smoke else list(range(n_folds)),
        arms=[a.id for a in canonical_arms()],
        max_features_per_omic=SMOKE_MAX_FEATURES if smoke else FULL_MAX_FEATURES,
        epochs=SMOKE_EPOCHS if smoke else None,
    )
    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)
    return cfg


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_cohort(cohort: str, layers: Sequence[str] = ASSAYS) -> Dict[str, Any]:
    """Complete-case PanCancer Atlas cohort with labeled subtype targets only."""
    data = load_pancan_aligned(
        cohort,
        list(layers),
        [ENDPOINT],
        missing_values=False,
        subtype_source="pancan",
    )
    y = data["targets"][ENDPOINT]
    keep = y.notna()
    if not bool(keep.all()):
        idx = keep[keep].index
        for key, val in list(data.items()):
            if key == "targets":
                data["targets"] = {t: s.loc[idx] for t, s in val.items() if hasattr(s, "loc")}
            elif hasattr(val, "loc"):
                data[key] = val.loc[idx]
    data["target"] = data["targets"][ENDPOINT]
    return data


def subset_layers(data: Mapping[str, Any], layers: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {k: v for k, v in data.items() if k not in ASSAYS}
    for layer in layers:
        out[layer] = data[layer]
    return out


def n_classes(data: Mapping[str, Any]) -> int:
    return int(np.asarray(data["target"]).astype(int).max()) + 1


# ---------------------------------------------------------------------------
# Training one cell
# ---------------------------------------------------------------------------
class CurveRecorder:
    """Per-epoch train/val losses for the collapse figure (unsupervised arms only)."""

    KEYS = ("total", "recon", "kl", "kl_unclamped", "mmd", "selection_total")

    def __init__(self) -> None:
        self.epochs: List[Dict[str, float]] = []

    def __call__(self, epoch, model=None, val_loader=None, device=None,
                 train_metrics=None, val_metrics=None, **_kw) -> None:
        row: Dict[str, float] = {"epoch": int(epoch)}
        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            if not isinstance(metrics, Mapping):
                continue
            for key in self.KEYS:
                if key not in metrics:
                    continue
                val = metrics[key]
                try:
                    row[f"{prefix}_{key}"] = float(val.item() if hasattr(val, "item") else val)
                except (TypeError, ValueError):
                    pass
        self.epochs.append(row)


def build_overrides(
    cfg: RunConfig,
    arm: Arm,
    *,
    cohort: str,
    layers: Sequence[str],
    partition_seed: int,
    output_dim: int,
) -> Dict[str, Any]:
    overrides = resolve_arm_config(arm)
    if cfg.epochs is not None:
        overrides["epochs"] = int(cfg.epochs)
    overrides.update(
        {
            "projects": [cohort],
            "layers": list(layers),
            "seed": MODEL_SEED,
            "split_seed": int(partition_seed),
            "outcome": [ENDPOINT],
            "task_type": "multiclass",
            "output_dim": int(output_dim),
            "fusion_type": FUSION,
            "cv_splits": int(cfg.n_folds),
            "max_features_per_omic": int(cfg.max_features_per_omic),
            "device": cfg.device,
        }
    )
    return overrides


def _capacity(args, data: Mapping[str, Any], layers: Sequence[str]) -> Dict[str, float]:
    """Parameter counts from a throwaway model (training frees the live one)."""
    try:
        from chiomics.common.distributed import RuntimeContext
        from chiomics.learning.repr_metrics import capacity_report
        from chiomics.learning.utils import create_fold_model

        cap = int(getattr(args, "max_features_per_omic", 0) or 0)
        dims = [int(data[m].shape[1]) for m in layers]
        if cap > 0:
            dims = [min(d, cap) for d in dims]
        runtime = RuntimeContext(
            device=torch.device("cpu"), parallelism="single", rank=0, local_rank=0,
            world_size=1,
        )
        built = create_fold_model(args, dims, int(args.output_dim), torch.device("cpu"), runtime)
        model = built[0] if isinstance(built, tuple) else built
        return {k: float(v) for k, v in capacity_report(model).items()}
    except Exception as exc:  # noqa: BLE001
        logger.warning("capacity report failed: %s", exc)
        return {}


def extract_metrics(result: Mapping[str, Any], layers: Sequence[str]) -> Dict[str, float]:
    """Flatten a ``run_single_fold`` result into the ablation metric names."""
    mapping = {
        "probe_macro_f1": "test_probe_main_f1",
        "probe_accuracy": "test_probe_main_accuracy",
        "probe_auc": "test_probe_main_auc",
        "head_macro_f1": "test_head_f1_macro",
        "head_accuracy": "test_head_accuracy",
        "head_auc": "test_head_auc",
        "val_head_macro_f1": "val_head_f1",
        "val_recon": "val_recon",
        "val_kl": "val_kl_final",
        "val_kl_unclamped": "val_kl_unclamped_final",
        "best_epoch": "selection_best_epoch",
        "epochs_ran": "epochs_ran",
        "stopped_early": "stopped_early",
    }
    out: Dict[str, float] = {}
    for name, key in mapping.items():
        val = result.get(key)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            out[name] = fval
    fracs = []
    for layer in layers:
        val = result.get(f"val_kl_frac_active_{layer}")
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            fracs.append(fval)
    if fracs:
        out["kl_frac_active_mean"] = float(np.mean(fracs))
    return out


def run_cell(
    cfg: RunConfig,
    arm: Arm,
    data: Mapping[str, Any],
    *,
    cohort: str,
    layers: Sequence[str],
    partition_seed: int,
    fold_idx: int,
    curves_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Train and evaluate one (arm, cohort, layers, partition, fold) cell."""
    from chiomics.learning.repr_metrics import CudaTimer

    overrides = build_overrides(
        cfg, arm, cohort=cohort, layers=layers, partition_seed=partition_seed,
        output_dim=n_classes(data),
    )
    args = build_deep_args(**overrides)
    device = torch.device(
        "cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    capacity = _capacity(args, data, layers)

    # A caller-supplied callback replaces the val_cls SelectionCallback that
    # run_single_fold installs for supervised runs, so curves are recorded for
    # unsupervised arms only (model selection is then unchanged).
    recorder = None
    if arm.curves and curves_path is not None:
        if bool(resolve_arm_config(arm).get("classification", True)):
            raise ValueError(f"Arm {arm.id}: curves are only allowed on unsupervised arms")
        recorder = CurveRecorder()

    regime = "+".join(layers) if len(layers) == 1 else MULTI_REGIME
    with CudaTimer(device) as timer:
        result = run_deep_fold(
            args,
            dict(data),
            int(fold_idx),
            device,
            unique_run_id=f"abl_{cfg.tier}_{arm.id}_{cohort}_{regime}_p{partition_seed}_f{fold_idx}",
            epoch_callback=recorder,
        )
    result = result if isinstance(result, Mapping) else {}
    metrics = extract_metrics(result, layers)
    metrics["runtime_s"] = float(timer.elapsed_s)
    for key in ("n_params_total", "n_params_fusion"):
        if key in capacity:
            metrics[key] = capacity[key]

    if recorder is not None and curves_path is not None:
        curves_path.parent.mkdir(parents=True, exist_ok=True)
        curves_path.write_text(
            json.dumps(
                {
                    "arm": arm.id, "cohort": cohort, "partition_seed": partition_seed,
                    "fold": fold_idx, "epochs": recorder.epochs,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    return metrics


EPOCH_KEYS = ("best_epoch", "epochs_ran", "stopped_early")


def metric_rows(
    *,
    arm: Arm,
    cohort: str,
    regime: str,
    partition_seed: int,
    fold: int,
    metrics: Mapping[str, float],
    n: Optional[int] = None,
) -> List[Dict[str, Any]]:
    epoch_vals = {k: metrics.get(k) for k in EPOCH_KEYS}
    rows = []
    for metric, value in metrics.items():
        if metric in EPOCH_KEYS:
            continue
        try:
            val = float(value)
        except (TypeError, ValueError):
            continue
        rows.append(
            tidy_row(
                paper=PAPER,
                experiment=arm.group,
                arm=arm.id,
                family=arm.name,
                fusion=FUSION,
                cohort=cohort,
                regime=regime,
                endpoint=ENDPOINT,
                fold=int(fold),
                seed=int(partition_seed),
                metric=metric,
                value=val,
                n=n,
                split_seed=int(partition_seed),
                model_seed=MODEL_SEED,
                partition_seed=int(partition_seed),
                best_epoch=epoch_vals.get("best_epoch"),
                epochs_ran=epoch_vals.get("epochs_ran"),
                stopped_early=epoch_vals.get("stopped_early"),
            )
        )
    return rows


def baseline_rows(
    cfg: RunConfig, data: Mapping[str, Any], *, cohort: str, partition_seed: int
) -> List[Dict[str, Any]]:
    """Non-neural references (concat+logit, PCA+logit, RF, late-fusion LR).

    Fit on the same train indices the neural folds use (partition-seeded
    ``neural_matched_fit_test_folds``), so they are paired with the arms.
    """
    from chiomics.baselines.simple import evaluate_simple_baselines

    raw = evaluate_simple_baselines(
        dict(data),
        list(ASSAYS),
        n_folds=int(cfg.n_folds),
        seed=int(partition_seed),
        model_seed=MODEL_SEED,
        max_features_per_omic=int(cfg.max_features_per_omic),
    )
    rows = []
    for r in raw:
        if int(r["fold"]) not in cfg.folds_to_run:
            continue
        rows.append(
            tidy_row(
                paper=PAPER,
                experiment="reference",
                arm=f"REF_{r['arm']}",
                family=str(r["arm"]),
                fusion="none",
                cohort=cohort,
                regime=MULTI_REGIME,
                endpoint=ENDPOINT,
                fold=int(r["fold"]),
                seed=int(partition_seed),
                metric=str(r["metric"]),
                value=float(r["value"]),
                n=r.get("n"),
                split_seed=int(partition_seed),
                model_seed=MODEL_SEED,
                partition_seed=int(partition_seed),
            )
        )
    return rows


def error_rows(
    *, arm_id: str, group: str, cohort: str, regime: str, partition_seed: int, fold: int
) -> List[Dict[str, Any]]:
    return [
        tidy_row(
            paper=PAPER, experiment=group, arm=arm_id, cohort=cohort, regime=regime,
            endpoint=ENDPOINT, fold=int(fold), seed=int(partition_seed), metric="error",
            value=1.0, partition_seed=int(partition_seed), model_seed=MODEL_SEED,
        )
    ]
