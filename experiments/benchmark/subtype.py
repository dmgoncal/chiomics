"""R-main: molecular subtype on real cohorts, every operator under both heads.

All labelled patients, partitions x folds, one model seed, fixed LR/WD. LGG is a
ceiling control with three operators and the linear head only.
"""

from __future__ import annotations

import logging

from chiomics.data.subtypes import cohort_modalities

from experiments.benchmark.common import (
    CEILING_CONTROL_COHORTS,
    CEILING_CONTROL_FUSIONS,
    MLP_HEAD_ARM_SUFFIX,
    PAPER1_FUSIONS,
    PRIMARY_ENDPOINT,
    RunConfig,
    already_complete,
    cell_key,
    checkpoint_metric_rows,
    finish_stage,
    head_type_for,
    hparam_fallback_cell,
    is_smoke,
    latent_path,
    load_frozen_config,
    load_real_aligned,
    metric_rows,
    primary_arm,
    protocol_hash,
    real_missing_values,
    real_patient_set,
    resume_state,
    run_fusion_fold,
    stage_dir,
    subtype_output_dim,
    task_loss_type_for,
)

logger = logging.getLogger(__name__)


def run(cfg: RunConfig) -> None:
    experiment = "subtype"
    stage_out = stage_dir(cfg.out_dir, experiment, cfg.tier)
    if already_complete(stage_out, force=cfg.force, cfg=cfg):
        logger.info("Skipping %s/%s", experiment, cfg.tier)
        return

    frozen = load_frozen_config()
    ref = hparam_fallback_cell()
    smoke = is_smoke(cfg)
    arm = primary_arm()
    rows, done = resume_state(stage_out, force=cfg.force)
    if done:
        logger.info("Resuming %s/%s with %d done cell(s)", experiment, cfg.tier, len(done))
    cell = {
        "learning_rate": float(ref["learning_rate"]),
        "weight_decay": float(ref["weight_decay"]),
        "hparam_config_id": int(ref["config_id"]),
        "hparam_fallback": smoke,
    }
    logger.info("protocol_hash=%s arm=%s lr=%g wd=%g", protocol_hash(frozen), arm,
                cell["learning_rate"], cell["weight_decay"])

    for cohort in cfg.cohorts:
        layers = cohort_modalities(cohort)
        try:
            k = subtype_output_dim(cohort)
            data = load_real_aligned(
                cohort, layers, targets=(PRIMARY_ENDPOINT,), missing_values=real_missing_values()
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to load %s: %s", cohort, exc)
            continue
        n = len(data["target"])
        logger.info("Cohort %s: n=%s classes=%s layers=%s", cohort, n, k, layers)

        if cohort in CEILING_CONTROL_COHORTS:
            plan = [(arm, f, "linear") for f in cfg.fusions if f in CEILING_CONTROL_FUSIONS]
        else:
            plan = [(arm, f, "linear") for f in cfg.fusions] + [
                (arm + MLP_HEAD_ARM_SUFFIX, f, "mlp") for f in cfg.fusions if f in PAPER1_FUSIONS
            ]
        for row_arm, fusion, head in plan:
            for fold_idx in range(cfg.n_folds):
                for partition_seed in cfg.seeds:
                    if cell_key(row_arm, cohort, fusion, fold_idx, partition_seed) in done:
                        continue
                    logger.info("cohort=%s arm=%s fusion=%s partition=%s fold=%s",
                                cohort, row_arm, fusion, partition_seed, fold_idx)
                    try:
                        metrics, _ = run_fusion_fold(
                            cfg=cfg,
                            data_aligned=data,
                            projects=[cohort],
                            layers=layers,
                            fusion_type=fusion,
                            seed=partition_seed,
                            fold_idx=fold_idx,
                            outcome=PRIMARY_ENDPOINT,
                            output_dim=k,
                            extra_overrides={
                                **cell,
                                "head_type": head_type_for(head),
                                "latents_path": latent_path(
                                    stage_out, arm=row_arm, cohort=cohort, fusion=fusion,
                                    fold=fold_idx, seed=partition_seed, model_seed=cfg.model_seed,
                                ),
                            },
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("%s", exc)
                        metrics = {"error": 1.0}
                    checkpoint_metric_rows(
                        stage_out,
                        rows,
                        done,
                        metric_rows(
                            experiment=experiment,
                            arm=row_arm,
                            fusion=fusion,
                            cohort=cohort,
                            regime="supervised",
                            endpoint=PRIMARY_ENDPOINT,
                            fold=fold_idx,
                            seed=partition_seed,
                            metrics=metrics,
                            n=n,
                            split_seed=partition_seed,
                            model_seed=cfg.model_seed,
                            partition_seed=partition_seed,
                            task_loss_type=task_loss_type_for("multiclass"),
                            config_id=int(ref["config_id"]),
                            fallback_flag=smoke,
                        ),
                    )

    finish_stage(
        stage_out,
        rows,
        cfg=cfg,
        experiment=experiment,
        extra_config={
            "protocol_hash": protocol_hash(frozen),
            "model_seed": cfg.model_seed,
            "real_patient_set": real_patient_set(),
            "mlp_head_arm": arm + MLP_HEAD_ARM_SUFFIX,
        },
    )
