"""Real-data stages R-mech and R-sup.

``real_mech``: six-assay complete cases, one fold assignment per (cohort,
partition) shared by every arm.
  * ``full``: six assays, every operator with the linear head, plus ``concat``
    with the MLP head (placement arm B);
  * ``single_<assay>``: each assay alone (``concat``, linear head), for the floors;
  * ``excl``: six assays minus the label-defining ones, as ``full``.
The best-single-assay floors are computed in the analysis.

``subtype_sup``: supervised-only deterministic backbone on the R-main patients,
four operators, linear head.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence, Tuple

from chiomics.data.subtypes import LABEL_DEFINING_LAYERS, cohort_modalities

from experiments.benchmark.common import (
    PRIMARY_ENDPOINT,
    RANKED_COHORTS,
    RunConfig,
    already_complete,
    cell_key,
    checkpoint_metric_rows,
    finish_stage,
    head_type_for,
    is_smoke,
    latent_path,
    load_real_aligned,
    metric_rows,
    real_missing_values,
    resume_state,
    run_fusion_fold,
    stage_dir,
    subtype_output_dim,
    task_loss_type_for,
)
from experiments.benchmark.synth import SUPERVISED_ONLY_OVERRIDES

logger = logging.getLogger(__name__)

PLACEMENT_B: Tuple[str, str] = ("concat", "mlp")
SUP_FUSIONS: Tuple[str, ...] = (
    "concat",
    "concat_mlp",
    "affine_product_rms",
    "transformer_shared_cls",
)


def modality_subset(data_full: Dict[str, Any], layers: List[str]) -> Dict[str, Any]:
    """The same patients restricted to ``layers``."""
    return {
        **{m: data_full[m] for m in layers},
        "targets": data_full["targets"],
        "target": data_full["target"],
    }


def excluded_layers(cohort: str) -> List[str]:
    """Six assays minus the label-defining layers (empty list if not applicable)."""
    defining = set(LABEL_DEFINING_LAYERS.get(cohort, ()))
    if not defining:
        return []
    return [m for m in cohort_modalities(cohort) if m not in defining]


def mech_plan(cohort: str, fusions: Sequence[str], *, smoke: bool = False) -> List[Dict[str, Any]]:
    """Arms for one cohort: dicts with arm, layers, fusion, head."""
    full_layers = list(cohort_modalities(cohort))
    plan: List[Dict[str, Any]] = []
    for f in fusions:
        plan.append({"arm": "full", "layers": full_layers, "fusion": f, "head": "linear"})
    plan.append(
        {"arm": "full", "layers": full_layers, "fusion": PLACEMENT_B[0], "head": PLACEMENT_B[1]}
    )
    singles = full_layers[:1] if smoke else full_layers
    for mod in singles:
        plan.append({"arm": f"single_{mod}", "layers": [mod], "fusion": "concat", "head": "linear"})
    excl = excluded_layers(cohort)
    if excl:
        for f in fusions:
            plan.append({"arm": "excl", "layers": excl, "fusion": f, "head": "linear"})
        plan.append(
            {"arm": "excl", "layers": excl, "fusion": PLACEMENT_B[0], "head": PLACEMENT_B[1]}
        )
    return plan


def _row_arm(item: Dict[str, Any]) -> str:
    return f"{item['arm']}_head{item['head']}"


def run_mech(cfg: RunConfig) -> None:
    experiment = "real_mech"
    stage_out = stage_dir(cfg.out_dir, experiment, cfg.tier)
    if already_complete(stage_out, force=cfg.force, cfg=cfg):
        logger.info("Skipping %s/%s", experiment, cfg.tier)
        return
    rows, done = resume_state(stage_out, force=cfg.force)
    smoke = is_smoke(cfg)
    cohorts = [c for c in cfg.cohorts if c in RANKED_COHORTS]
    for cohort in cohorts:
        full_layers = list(cohort_modalities(cohort))
        try:
            k = subtype_output_dim(cohort)
            cc_full = load_real_aligned(
                cohort, full_layers, targets=(PRIMARY_ENDPOINT,), missing_values=False
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load %s: %s", cohort, exc)
            continue
        n = len(cc_full["target"])
        for item in mech_plan(cohort, cfg.fusions, smoke=smoke):
            data = modality_subset(cc_full, list(item["layers"]))
            row_arm = _row_arm(item)
            for partition_seed in cfg.seeds:
                for fold_idx in range(cfg.n_folds):
                    key = cell_key(row_arm, cohort, item["fusion"], fold_idx, partition_seed)
                    if key in done:
                        continue
                    logger.info(
                        "real_mech cohort=%s arm=%s fusion=%s layers=%s partition=%s fold=%s",
                        cohort, row_arm, item["fusion"], item["layers"], partition_seed,
                        fold_idx,
                    )
                    try:
                        metrics, _ = run_fusion_fold(
                            cfg=cfg,
                            data_aligned=data,
                            projects=[cohort],
                            layers=list(item["layers"]),
                            fusion_type=item["fusion"],
                            seed=partition_seed,
                            fold_idx=fold_idx,
                            outcome=PRIMARY_ENDPOINT,
                            output_dim=k,
                            task_type="multiclass",
                            extra_overrides={
                                "head_type": head_type_for(item["head"]),
                                "missing_values": False,
                                "latents_path": latent_path(
                                    stage_out, arm=row_arm, cohort=cohort,
                                    fusion=item["fusion"], fold=fold_idx,
                                    seed=partition_seed, model_seed=cfg.model_seed,
                                ),
                            },
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("%s", exc)
                        metrics = {"error": 1.0}
                    checkpoint_metric_rows(
                        stage_out, rows, done,
                        metric_rows(
                            experiment=experiment,
                            arm=row_arm,
                            fusion=item["fusion"],
                            cohort=cohort,
                            regime="complete_case",
                            endpoint=PRIMARY_ENDPOINT,
                            fold=fold_idx,
                            seed=partition_seed,
                            metrics=metrics,
                            n=n,
                            split_seed=partition_seed,
                            model_seed=cfg.model_seed,
                            partition_seed=partition_seed,
                            task_loss_type=task_loss_type_for("multiclass"),
                        ),
                    )
    finish_stage(
        stage_out, rows, cfg=cfg, experiment=experiment, endpoint=PRIMARY_ENDPOINT,
        extra_config={
            "patient_set": "complete_case",
            "label_defining_layers": {c: list(LABEL_DEFINING_LAYERS.get(c, ())) for c in cohorts},
            "excluded_inputs": {c: excluded_layers(c) for c in cohorts},
            "placement_b": list(PLACEMENT_B),
        },
    )
    logger.info("Wrote %d rows to %s", len(rows), stage_out)


def run_sup(cfg: RunConfig) -> None:
    experiment = "subtype_sup"
    stage_out = stage_dir(cfg.out_dir, experiment, cfg.tier)
    if already_complete(stage_out, force=cfg.force, cfg=cfg):
        logger.info("Skipping %s/%s", experiment, cfg.tier)
        return
    rows, done = resume_state(stage_out, force=cfg.force)
    fusions = [f for f in cfg.fusions if f in SUP_FUSIONS]
    cohorts = [c for c in cfg.cohorts if c in RANKED_COHORTS]
    for cohort in cohorts:
        layers = list(cohort_modalities(cohort))
        try:
            k = subtype_output_dim(cohort)
            data = load_real_aligned(
                cohort, layers, targets=(PRIMARY_ENDPOINT,),
                missing_values=real_missing_values(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load %s: %s", cohort, exc)
            continue
        n = len(data["target"])
        for fusion in fusions:
            for partition_seed in cfg.seeds:
                for fold_idx in range(cfg.n_folds):
                    if cell_key("sup_headlinear", cohort, fusion, fold_idx, partition_seed) in done:
                        continue
                    try:
                        metrics, _ = run_fusion_fold(
                            cfg=cfg, data_aligned=data, projects=[cohort], layers=layers,
                            fusion_type=fusion, seed=partition_seed, fold_idx=fold_idx,
                            outcome=PRIMARY_ENDPOINT, output_dim=k, task_type="multiclass",
                            extra_overrides={
                                "head_type": "linear",
                                **SUPERVISED_ONLY_OVERRIDES,
                                "latents_path": latent_path(
                                    stage_out, arm="sup_headlinear", cohort=cohort,
                                    fusion=fusion, fold=fold_idx, seed=partition_seed,
                                    model_seed=cfg.model_seed,
                                ),
                            },
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("%s", exc)
                        metrics = {"error": 1.0}
                    checkpoint_metric_rows(
                        stage_out, rows, done,
                        metric_rows(
                            experiment=experiment, arm="sup_headlinear", fusion=fusion,
                            cohort=cohort, regime="supervised_only", endpoint=PRIMARY_ENDPOINT,
                            fold=fold_idx, seed=partition_seed, metrics=metrics, n=n,
                            split_seed=partition_seed, model_seed=cfg.model_seed,
                            partition_seed=partition_seed,
                            task_loss_type=task_loss_type_for("multiclass"),
                        ),
                    )
    finish_stage(
        stage_out, rows, cfg=cfg, experiment=experiment, endpoint=PRIMARY_ENDPOINT,
        extra_config={"backbone": "supervised_only", "overrides": dict(SUPERVISED_ONLY_OVERRIDES)},
    )
    logger.info("Wrote %d rows to %s", len(rows), stage_out)
