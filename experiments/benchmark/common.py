"""Protocol constants, resumable stage I/O and the single-fit wrapper."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import torch

from experiments.common.manifest import build_manifest, write_manifest
from experiments.common.results import append_results, tidy_row
from experiments.common.runner import build_deep_args, run_deep_fold
from chiomics.common.constants import FUSION_MAP
from chiomics.data.pancan import load_pancan_aligned
from chiomics.data.subtypes import (
    FUSION_BENCHMARK_COHORTS,
    MOLECULAR_SUBTYPE_ENDPOINT,
    cohort_modalities,
    resolve_molecular_subtype,
)
from chiomics.learning.repr_metrics import CudaTimer, capacity_report

logger = logging.getLogger(__name__)

PAPER = "p1_fusion_benchmark"
PRIMARY_ENDPOINT = MOLECULAR_SUBTYPE_ENDPOINT
PRIMARY_METRIC = "macro_f1"

# Every fit uses the reference cell (id 2: lr 1e-4, wd 1e-3). The grid is part of
# the protocol hash only.
HPARAM_GRID: Tuple[Dict[str, float], ...] = (
    {"config_id": 0, "learning_rate": 3e-5, "weight_decay": 1e-3},
    {"config_id": 1, "learning_rate": 3e-5, "weight_decay": 1e-2},
    {"config_id": 2, "learning_rate": 1e-4, "weight_decay": 1e-3},
    {"config_id": 3, "learning_rate": 1e-4, "weight_decay": 1e-2},
    {"config_id": 4, "learning_rate": 3e-4, "weight_decay": 1e-3},
    {"config_id": 5, "learning_rate": 3e-4, "weight_decay": 1e-2},
)
HPARAM_FALLBACK_CONFIG_ID = 2
CONFIRMATORY_MODEL_SEED = 42
PARTITION_SEEDS: Tuple[int, ...] = (701, 702, 703, 704, 705)
EARLY_STOP_PATIENCE_SYNTH = 40
OPERATOR_PROTOCOL_VERSION = "p1_v4"
# Keys of frozen_config.json that describe the protocol rather than training flags.
PROTOCOL_META_KEYS: Tuple[str, ...] = (
    "notes",
    "partition_seeds",
    "confirmatory_model_seed",
    "real_patient_set",
    "real_hparam_policy",
    "synth_hparam_policy",
    "synth_world_design",
)
PATIENT_SET_ALL = "all_labelled"
PATIENT_SET_COMPLETE = "complete_case"

SMOKE_COHORTS: Tuple[str, ...] = ("brca",)
FULL_COHORTS: Tuple[str, ...] = FUSION_BENCHMARK_COHORTS
SMOKE_SEEDS: Tuple[int, ...] = (701,)
FULL_SEEDS: Tuple[int, ...] = PARTITION_SEEDS
SMOKE_FOLDS = 1
FULL_FOLDS = 5
SMOKE_EPOCHS = 3
SMOKE_MAX_FEATURES = 256
SMOKE_FUSIONS: Tuple[str, ...] = ("concat", "self_attn")

PAPER1_FUSIONS: Tuple[str, ...] = (
    "concat",
    "avg",
    "concat_mlp",
    "affine_product_rms",
    "lowrank_bilinear",
    "modality_mlp_softattn",
    "self_attn",
    "transformer_shared_cls",
)
# Head labels in arm names -> ``--head_type``. The MLP head is C∘G, with the same
# G as inside ``concat_mlp``.
HEAD_TYPE_BY_LABEL: Dict[str, str] = {"linear": "linear", "mlp": "joint_mlp"}
# LGG is a ceiling control: three operators, linear head, never ranked.
CEILING_CONTROL_COHORTS: Tuple[str, ...] = ("lgg",)
CEILING_CONTROL_FUSIONS: Tuple[str, ...] = ("concat", "concat_mlp", "transformer_shared_cls")
RANKED_COHORTS: Tuple[str, ...] = ("brca", "ucec", "stad", "sarc")
TYPE_EMBEDDING_FUSIONS: Tuple[str, ...] = ("self_attn", "transformer_shared_cls")
LOWRANK_BILINEAR_RANK = 16
MLP_HEAD_ARM_SUFFIX = "_mlp_head"

_ATTENTION_FUSIONS = ("self_attn", "transformer_shared_cls")
_ATTENTION_KWARGS: Dict[str, Any] = {
    "num_heads": 1,
    "num_layers": 1,
    "pooling": "mean",
    "attn_dropout": 0.2,
    "activation": "gelu",
    "norm_first": True,
}

FROZEN_CONFIG_PATH = Path(__file__).resolve().parent / "frozen_config.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "benchmark"


@dataclass
class RunConfig:
    tier: str
    out_dir: Path
    device: str
    seeds: List[int]  # partition seeds
    n_folds: int
    cohorts: List[str]
    fusions: List[str]
    max_features_per_omic: int = 2000
    force: bool = False
    epochs: Optional[int] = None
    model_seed: int = CONFIRMATORY_MODEL_SEED
    world_seeds: Optional[List[int]] = None
    blocks: Optional[List[str]] = None


def head_type_for(label: str) -> str:
    try:
        return HEAD_TYPE_BY_LABEL[str(label)]
    except KeyError as exc:
        raise ValueError(f"Unknown head label {label!r}") from exc


def paper1_fusion_kwargs(
    fusion_type: str,
    *,
    model_seed: Optional[int] = None,
    type_embedding: bool = True,
) -> Dict[str, Any]:
    """Fusion kwargs of the protocol.

    ``model_seed`` seeds P (``concat``, ``concat_mlp``) and G (``concat_mlp``) from
    private streams so the placement pair starts identical. ``type_embedding=False``
    is the type-embedding sensitivity arm.
    """
    kwargs: Dict[str, Any] = {}
    if fusion_type in _ATTENTION_FUSIONS:
        kwargs.update(_ATTENTION_KWARGS)
    if fusion_type in TYPE_EMBEDDING_FUSIONS:
        kwargs["modality_type_embedding"] = bool(type_embedding)
    if fusion_type in {"concat", "concat_mlp"} and model_seed is not None:
        kwargs["init_seed"] = int(model_seed)
    if fusion_type == "lowrank_bilinear":
        kwargs["rank"] = int(LOWRANK_BILINEAR_RANK)
    return kwargs


def load_frozen_config() -> Dict[str, Any]:
    """Training flags of frozen_config.json (protocol keys removed)."""
    with open(FROZEN_CONFIG_PATH, encoding="utf-8") as handle:
        cfg = json.load(handle)
    for key in PROTOCOL_META_KEYS:
        cfg.pop(key, None)
    return cfg


def load_protocol_meta() -> Dict[str, Any]:
    with open(FROZEN_CONFIG_PATH, encoding="utf-8") as handle:
        raw = json.load(handle)
    return {k: raw[k] for k in PROTOCOL_META_KEYS if k in raw}


def real_patient_set() -> str:
    value = str(load_protocol_meta().get("real_patient_set", PATIENT_SET_COMPLETE))
    if value not in (PATIENT_SET_ALL, PATIENT_SET_COMPLETE):
        raise ValueError(f"Unknown real_patient_set {value!r}")
    return value


def real_missing_values() -> bool:
    """Whether real-data stages keep patients with missing assays."""
    return real_patient_set() == PATIENT_SET_ALL


def primary_arm() -> str:
    return "all_patients" if real_missing_values() else "complete_case"


def hparam_fallback_cell() -> Dict[str, float]:
    return dict(HPARAM_GRID[HPARAM_FALLBACK_CONFIG_ID])


def protocol_hash(frozen: Optional[Mapping[str, Any]] = None) -> str:
    """Short hash of everything that defines the protocol; stamped into every stage."""
    cfg = dict(frozen) if frozen is not None else load_frozen_config()
    meta = load_protocol_meta()
    if frozen is not None:
        meta.update({k: frozen[k] for k in PROTOCOL_META_KEYS if k in frozen})
    payload = {
        "grid": [
            {
                "config_id": int(c["config_id"]),
                "learning_rate": float(c["learning_rate"]),
                "weight_decay": float(c["weight_decay"]),
            }
            for c in HPARAM_GRID
        ],
        "fallback_config_id": int(HPARAM_FALLBACK_CONFIG_ID),
        "operator_protocol_version": OPERATOR_PROTOCOL_VERSION,
        "optimizer": cfg.get("optimizer"),
        "dropout": cfg.get("dropout"),
        "epochs": cfg.get("epochs"),
        "early_stop_patience": cfg.get("early_stop_patience"),
        "early_stop_metric": cfg.get("early_stop_metric"),
        "selection_metric": cfg.get("selection_metric"),
        "latent": cfg.get("latent"),
        "reduction": cfg.get("reduction"),
        "constant_bottleneck": cfg.get("constant_bottleneck"),
        "learning_rate": cfg.get("learning_rate"),
        "weight_decay": cfg.get("weight_decay"),
        "real_patient_set": meta.get("real_patient_set"),
        "real_hparam_policy": meta.get("real_hparam_policy"),
        "cls_warmup_start": cfg.get("cls_warmup_start"),
        "cls_warmup_epochs": cfg.get("cls_warmup_epochs"),
        "early_stop_warmup_epochs": cfg.get("early_stop_warmup_epochs"),
        "scheduler_respect_warmup": cfg.get("scheduler_respect_warmup"),
        "selection_respect_warmup": cfg.get("selection_respect_warmup"),
        "head_type": cfg.get("head_type"),
        "synth_hparam_policy": meta.get("synth_hparam_policy"),
        "fusions": list(PAPER1_FUSIONS),
        "head_type_by_label": dict(HEAD_TYPE_BY_LABEL),
        "type_embedding_fusions": list(TYPE_EMBEDDING_FUSIONS),
        "lowrank_rank": int(LOWRANK_BILINEAR_RANK),
        "evaluate_mlp_probe": cfg.get("evaluate_mlp_probe"),
        "synth_world_design": meta.get("synth_world_design"),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def extract_val_cls(fold_result: Mapping[str, Any]) -> float:
    """Validation task loss of the selected checkpoint."""
    for key in ("selection_best_value", "val_cls_selected", "best_val_selection_total"):
        if key in fold_result and fold_result[key] is not None:
            try:
                val = float(fold_result[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                return val
    return float("nan")


def task_loss_type_for(task_type: str) -> str:
    return "cox" if task_type == "survival" else "ce"


def is_smoke(tier_or_cfg: Any) -> bool:
    tier = tier_or_cfg.tier if hasattr(tier_or_cfg, "tier") else str(tier_or_cfg)
    return tier == "smoke"


def validate_stage_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    cfg: RunConfig,
    experiment: str,
) -> None:
    """Full tier only: refuse error rows, and for ``subtype`` require every primary cell."""
    if is_smoke(cfg):
        return
    if not rows:
        raise RuntimeError(f"Full-tier {experiment}: no result rows written")

    df = pd.DataFrame(list(rows))
    if "metric" in df.columns and (df["metric"] == "error").any():
        err_keys = [k for k in ("arm", "cohort", "fusion", "fold", "seed") if k in df.columns]
        bad = df.loc[df["metric"] == "error", err_keys].drop_duplicates()
        raise RuntimeError(
            f"Full-tier {experiment}: {len(bad)} error cell(s) "
            f"(showing up to 20): {bad.to_dict('records')[:20]}"
        )
    if experiment != "subtype":
        return

    arm = primary_arm()
    sub = df[(df["arm"] == arm) & (df["metric"] == PRIMARY_METRIC)]
    present = {
        (str(r["cohort"]), str(r["fusion"]), int(r["fold"]), int(r["seed"]))
        for _, r in sub.iterrows()
    }
    missing = []
    for cohort in cfg.cohorts:
        allowed = CEILING_CONTROL_FUSIONS if cohort in CEILING_CONTROL_COHORTS else None
        for fusion in cfg.fusions:
            if allowed is not None and fusion not in allowed:
                continue
            for fold in range(cfg.n_folds):
                for seed in cfg.seeds:
                    key = (str(cohort), str(fusion), int(fold), int(seed))
                    if key not in present:
                        missing.append(key)
    if missing:
        raise RuntimeError(
            f"Full-tier {experiment}: {len(missing)} missing primary cell(s) "
            f"(cohort, fusion, fold, seed); showing up to 20: {missing[:20]}"
        )


def select_cohorts(tier: str) -> List[str]:
    return list(SMOKE_COHORTS if is_smoke(tier) else FULL_COHORTS)


def select_fusions(tier: str) -> List[str]:
    return list(SMOKE_FUSIONS if is_smoke(tier) else PAPER1_FUSIONS)


def default_seeds(tier: str) -> List[int]:
    return list(SMOKE_SEEDS if is_smoke(tier) else FULL_SEEDS)


def default_folds(tier: str) -> int:
    return SMOKE_FOLDS if is_smoke(tier) else FULL_FOLDS


def default_max_features(tier: str) -> int:
    return SMOKE_MAX_FEATURES if is_smoke(tier) else 8000


def fusion_family(fusion: str) -> str:
    return "deterministic" if fusion in FUSION_MAP else "other"


# ---- Stage directories, resume and completion -------------------------------

def stage_dir(out_dir: Path, experiment: str, tier: str) -> Path:
    path = Path(out_dir) / experiment / tier
    path.mkdir(parents=True, exist_ok=True)
    return path


def latent_path(
    stage_out: Path,
    *,
    arm: str,
    cohort: str,
    fusion: str,
    fold: int,
    seed: int,
    model_seed: int = CONFIRMATORY_MODEL_SEED,
) -> str:
    """Latent dump of one cell, named by the columns that identify its rows."""
    name = f"{arm}__{cohort}__{fusion}__fold{int(fold)}__seed{int(seed)}__ms{int(model_seed)}.npz"
    return str(Path(stage_out) / "latents" / name)


def results_path(stage_out: Path) -> Path:
    return Path(stage_out) / "results.parquet"


def manifest_path(stage_out: Path) -> Path:
    return Path(stage_out) / "manifest.json"


def completion_stamp_path(stage_out: Path) -> Path:
    return Path(stage_out) / "completion_stamp.json"


def _load_completion_stamp(stage_out: Path) -> Optional[Dict[str, Any]]:
    path = completion_stamp_path(stage_out)
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_completion_stamp(stage_out: Path, cfg: RunConfig) -> Path:
    """Merge this job's cohorts, fusions and seeds into the stage's completion stamp."""
    stage_out = Path(stage_out)
    stage_out.mkdir(parents=True, exist_ok=True)
    prev = _load_completion_stamp(stage_out) or {}
    stamp = {
        "cohorts": sorted({str(c) for c in prev.get("cohorts") or []} | {str(c) for c in cfg.cohorts}),
        "fusions": sorted({str(f) for f in prev.get("fusions") or []} | {str(f) for f in cfg.fusions}),
        "seeds": sorted({int(s) for s in prev.get("seeds") or []} | {int(s) for s in cfg.seeds}),
        "n_folds": int(cfg.n_folds),
        "tier": str(cfg.tier),
    }
    path = completion_stamp_path(stage_out)
    write_json_atomic(path, stamp)
    return path


def already_complete(stage_out: Path, *, force: bool = False, cfg: RunConfig) -> bool:
    """True when the completion stamp covers every cohort, fusion and seed of *cfg*."""
    if force:
        return False
    stamp = _load_completion_stamp(Path(stage_out))
    if stamp is None:
        return False
    return (
        {str(c) for c in cfg.cohorts} <= {str(c) for c in stamp.get("cohorts") or []}
        and {str(f) for f in cfg.fusions} <= {str(f) for f in stamp.get("fusions") or []}
        and {int(s) for s in cfg.seeds} <= {int(s) for s in stamp.get("seeds") or []}
        and int(stamp.get("n_folds", -1)) == int(cfg.n_folds)
    )


def _as_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def cell_key(
    arm: Any = None,
    cohort: Any = None,
    fusion: Any = None,
    fold: Any = None,
    seed: Any = None,
    model_seed: Any = None,
    *,
    row: Optional[Mapping[str, Any]] = None,
) -> Tuple[Any, ...]:
    """Resume key of one fit: (arm, cohort, fusion, fold, partition seed, model seed)."""
    src = dict(row) if row is not None else {}
    ms = _as_int(model_seed if model_seed is not None else src.get("model_seed"))
    return (
        str(arm if arm is not None else src.get("arm")),
        str(cohort if cohort is not None else src.get("cohort")),
        str(fusion if fusion is not None else src.get("fusion")),
        int(fold if fold is not None else src.get("fold")),
        int(seed if seed is not None else src.get("seed")),
        int(ms if ms is not None else CONFIRMATORY_MODEL_SEED),
    )


def load_partial_rows(stage_out: Path) -> List[Dict[str, Any]]:
    """Rows already written by an interrupted run (parquet, else csv)."""
    stage_out = Path(stage_out)
    for path in (results_path(stage_out), stage_out / "results.csv"):
        if not (path.is_file() and path.stat().st_size > 0):
            continue
        try:
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load partial results from %s: %s", path, exc)
            return []
        return df.to_dict(orient="records")
    return []


def _row_cell_keys(rows: Sequence[Mapping[str, Any]], *, skip_errors: bool = False) -> set:
    keys: set = set()
    for row in rows:
        if skip_errors and str(row.get("metric", "")) == "error":
            continue
        try:
            keys.add(cell_key(row=row))
        except (TypeError, ValueError, KeyError):
            continue
    return keys


def done_cell_keys(rows: Sequence[Mapping[str, Any]]) -> set:
    """Cells with at least one non-error row; error cells are retried on resume."""
    return _row_cell_keys(rows, skip_errors=True)


def resume_state(stage_out: Path, *, force: bool = False) -> Tuple[List[Dict[str, Any]], set]:
    if force:
        return [], set()
    rows = load_partial_rows(stage_out)
    return rows, done_cell_keys(rows)


def checkpoint_metric_rows(
    stage_out: Path,
    rows: List[Dict[str, Any]],
    done: set,
    new_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Replace the cells of ``new_rows`` in ``rows``, rewrite the results file, update ``done``."""
    if not new_rows:
        return
    drop_keys = _row_cell_keys(new_rows)
    rows[:] = [r for r in rows if cell_key(row=r) not in drop_keys]
    rows.extend(dict(r) for r in new_rows)
    Path(stage_out).mkdir(parents=True, exist_ok=True)
    append_results(str(results_path(stage_out)), rows, overwrite=True)
    done -= drop_keys
    done.update(done_cell_keys(new_rows))


def finish_stage(
    stage_out: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    cfg: RunConfig,
    experiment: str,
    modalities: Optional[Sequence[str]] = None,
    endpoint: str = PRIMARY_ENDPOINT,
    extra_config: Optional[Mapping[str, Any]] = None,
) -> Path:
    validate_stage_results(rows, cfg=cfg, experiment=experiment)
    rp = results_path(stage_out)
    append_results(str(rp), rows, overwrite=True)
    mods = list(modalities) if modalities is not None else list(
        cohort_modalities(cfg.cohorts[0]) if cfg.cohorts else ("rnaseq",)
    )
    config_dict: Dict[str, Any] = {
        "tier": cfg.tier,
        "device": cfg.device,
        "fusions": cfg.fusions,
        "n_rows": len(rows),
        "max_features_per_omic": cfg.max_features_per_omic,
    }
    if extra_config:
        config_dict.update(dict(extra_config))
    manifest = build_manifest(
        paper=PAPER,
        experiment=experiment,
        config_dict=config_dict,
        cohorts=cfg.cohorts,
        modalities=mods,
        endpoint=endpoint,
        seeds=cfg.seeds,
        folds=list(range(cfg.n_folds)),
    )
    write_manifest(str(manifest_path(stage_out)), manifest)
    write_completion_stamp(stage_out, cfg)
    return rp


# ---- One fit -----------------------------------------------------------------

_HEAD_METRIC_KEYS = (
    "test_head_f1_macro",
    "test_head_accuracy",
    "test_head_auc",
    "test_head_auprc",
    "head_f1_macro",
    "head_accuracy",
    "head_auc",
    "val_head_f1",
    "val_head_auc",
    "val_head_accuracy",
    "best_epoch",
    "epochs_ran",
    "stopped_early",
    "selection_best_epoch",
    "test_probe_main_f1",
    "test_probe_main_accuracy",
    "test_probe_main_auc",
    "test_head_log_loss",
    "test_probe_main_log_loss",
    "test_probe_mlp_f1",
    "test_probe_mlp_accuracy",
    "test_probe_mlp_log_loss",
    "test_probe_modcat_f1",
    "test_probe_modcat_log_loss",
    "test_probe_modcat_mlp_f1",
    "test_probe_modcat_mlp_log_loss",
    "test_ari",
    "test_nmi",
    "test_silhouette",
)


def extract_head_metrics(fold_result: Mapping[str, Any]) -> Dict[str, float]:
    """Test-fold metrics of one fit, with short aliases for the head readouts."""
    out: Dict[str, float] = {}
    for key in _HEAD_METRIC_KEYS:
        if fold_result.get(key) is not None:
            try:
                out[key] = float(fold_result[key])
            except (TypeError, ValueError):
                pass
    for alias, sources in (
        ("macro_f1", ("test_head_f1_macro", "head_f1_macro")),
        ("accuracy", ("test_head_accuracy", "head_accuracy")),
        ("auc", ("test_head_auc", "head_auc")),
        ("log_loss", ("test_head_log_loss",)),
    ):
        for k in sources:
            if k in out:
                out[alias] = out[k]
                break
    return out


def load_real_aligned(
    cohort: str,
    layers: Sequence[str],
    *,
    targets: Sequence[str] = (PRIMARY_ENDPOINT,),
    missing_values: bool = False,
) -> Dict[str, Any]:
    """One PanCancer Atlas cohort, restricted to patients labelled for the first target."""
    data = load_pancan_aligned(cohort, list(layers), list(targets), missing_values=missing_values)
    primary = next((t for t in targets if t in data.get("targets", {})), None)
    if primary is not None:
        mask = data["targets"][primary].notna()
        if not bool(mask.all()):
            keep = mask[mask].index
            for key, val in list(data.items()):
                if key == "targets":
                    data["targets"] = {t: s.loc[keep] for t, s in val.items() if hasattr(s, "loc")}
                elif hasattr(val, "loc"):
                    data[key] = val.loc[keep]
        data["target"] = data["targets"][primary]
    return data


def subtype_output_dim(cohort: str) -> int:
    _codes, names, _counts = resolve_molecular_subtype(cohort, subtype_source="pancan")
    if len(names) < 2:
        raise RuntimeError(f"Cohort {cohort} has <2 subtype classes: {names}")
    return len(names)


def deep_overrides(
    *,
    cfg: RunConfig,
    projects: Sequence[str],
    layers: Sequence[str],
    fusion_type: str,
    seed: int,
    outcome: str = PRIMARY_ENDPOINT,
    output_dim: int = 2,
    task_type: str = "multiclass",
) -> Dict[str, Any]:
    """Training flags of one fit: the frozen config plus cell-specific values.

    ``seed`` is the partition seed; the model is initialised from ``cfg.model_seed``.
    """
    frozen = load_frozen_config()
    if cfg.epochs is not None:
        frozen["epochs"] = int(cfg.epochs)
    elif is_smoke(cfg):
        frozen["epochs"] = SMOKE_EPOCHS
    return {
        **frozen,
        "projects": list(projects),
        "layers": list(layers),
        "seed": int(cfg.model_seed),
        "split_seed": int(seed),
        "outcome": [outcome],
        "task_type": task_type,
        "output_dim": int(output_dim),
        "classification": True,
        "fusion_type": fusion_type,
        "fusion_kwargs": paper1_fusion_kwargs(fusion_type, model_seed=int(cfg.model_seed)),
        "head_init_seed": int(cfg.model_seed),
        "cv_splits": int(cfg.n_folds),
        "max_features_per_omic": int(cfg.max_features_per_omic),
        "device": cfg.device,
        # Framework evaluations the benchmark does not use.
        "evaluate_clinical_probes": False,
        "run_explainability": False,
    }


def _capacity_from_args(args, data_aligned: Mapping[str, Any], layers: Sequence[str]) -> Dict[str, Any]:
    """Parameter counts of a throwaway copy of the model."""
    try:
        from chiomics.common.distributed import RuntimeContext
        from chiomics.learning.utils import create_fold_model

        input_dims = [int(data_aligned[m].shape[1]) for m in layers]
        cap_feat = int(getattr(args, "max_features_per_omic", 0) or 0)
        if cap_feat > 0:
            input_dims = [min(d, cap_feat) for d in input_dims]
        device = torch.device("cpu")
        runtime = RuntimeContext(device=device, parallelism="single", rank=0, local_rank=0, world_size=1)
        built = create_fold_model(args, input_dims, int(getattr(args, "output_dim", 2)), device, runtime)
        model = built[0] if isinstance(built, tuple) else built
        return capacity_report(model)
    except Exception as exc:  # noqa: BLE001
        logger.warning("capacity_from_args failed: %s", exc)
        return {}


def fit_run_id(overrides: Mapping[str, Any]) -> Optional[str]:
    """``<stage>__<cell>__<12 hex>`` for fits that dump latents, else None."""
    path = overrides.get("latents_path")
    if not path:
        return None
    path = Path(path)
    return f"{path.parents[2].name}__{path.stem}__{uuid.uuid4().hex[:12]}"


def run_fusion_fold(
    *,
    cfg: RunConfig,
    data_aligned: Dict[str, Any],
    projects: Sequence[str],
    layers: Sequence[str],
    fusion_type: str,
    seed: int,
    fold_idx: int,
    outcome: str,
    output_dim: int,
    task_type: str = "multiclass",
    extra_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train and evaluate one fold; return (metrics, parameter counts)."""
    overrides = deep_overrides(
        cfg=cfg,
        projects=projects,
        layers=layers,
        fusion_type=fusion_type,
        seed=seed,
        outcome=outcome,
        output_dim=output_dim,
        task_type=task_type,
    )
    if extra_overrides:
        overrides.update(dict(extra_overrides))
    args = build_deep_args(**overrides)
    device = torch.device("cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    cap = _capacity_from_args(args, data_aligned, layers)
    with CudaTimer(device) as timer:
        result = run_deep_fold(args, data_aligned, fold_idx, device, unique_run_id=fit_run_id(overrides))
    result = result if isinstance(result, Mapping) else {}
    metrics: Dict[str, Any] = extract_head_metrics(result)
    metrics["runtime_s"] = timer.elapsed_s
    if timer.peak_mem_bytes is not None:
        metrics["peak_mem_bytes"] = float(timer.peak_mem_bytes)
    for key, val in result.items():
        if "embeddings_path" in str(key) and val:
            metrics["embeddings_path"] = str(val)
    for key in ("split_seed", "model_seed"):
        if key in result:
            metrics[key] = float(result[key])
    val_cls = extract_val_cls(result)
    if math.isfinite(val_cls):
        metrics["val_cls"] = val_cls
    if "hparam_config_id" in overrides:
        metrics["hparam_config_id"] = float(overrides["hparam_config_id"])
    metrics.update({f"cap_{k}": float(v) for k, v in cap.items() if isinstance(v, (int, float))})
    return metrics, cap


def metric_rows(
    *,
    experiment: str,
    arm: str,
    fusion: str,
    cohort: str,
    regime: str,
    endpoint: str,
    fold: int,
    seed: int,
    metrics: Mapping[str, float],
    n: Optional[int] = None,
    split_seed: Optional[int] = None,
    model_seed: Optional[int] = None,
    partition_seed: Optional[int] = None,
    task_loss_type: Optional[str] = None,
    config_id: Optional[int] = None,
    fallback_flag: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """One tidy row per scalar metric of a fit. ``seed`` is the partition seed."""
    partition_seed_val = int(partition_seed) if partition_seed is not None else int(seed)
    split_seed_val = int(split_seed) if split_seed is not None else partition_seed_val
    model_seed_val = int(model_seed) if model_seed is not None else int(CONFIRMATORY_MODEL_SEED)
    epoch_keys = ("best_epoch", "epochs_ran", "stopped_early")
    skip = epoch_keys + ("split_seed", "model_seed", "partition_seed", "hparam_config_id", "embeddings_path")
    epoch_vals = {k: float(metrics[k]) for k in epoch_keys if metrics.get(k) is not None}
    rows = []
    for metric, value in metrics.items():
        if metric in skip:
            continue
        try:
            val = float(value)
        except (TypeError, ValueError):
            continue
        rows.append(
            tidy_row(
                paper=PAPER,
                experiment=experiment,
                arm=arm,
                family=fusion_family(fusion),
                fusion=fusion,
                cohort=cohort,
                regime=regime,
                endpoint=endpoint,
                fold=fold,
                seed=partition_seed_val,
                metric=metric,
                value=val,
                n=n,
                split_seed=split_seed_val,
                model_seed=model_seed_val,
                partition_seed=partition_seed_val,
                task_loss_type=task_loss_type,
                config_id=config_id,
                fallback_flag=fallback_flag,
                best_epoch=epoch_vals.get("best_epoch"),
                epochs_ran=epoch_vals.get("epochs_ran"),
                stopped_early=epoch_vals.get("stopped_early"),
            )
        )
    return rows
