"""Framework ablations: development ladder, collapse branch, knock-outs, knock-ins, architecture.

  python -m experiments.ablations.run --tier smoke --device cpu
  python -m experiments.ablations.run --tier full --device cuda
  python -m experiments.ablations.run --tier full --cohorts brca --arms BASE K1 K2
  python -m experiments.ablations.run --tier full --report-only

Results resume cell by cell under ``<out-dir>/<tier>/``; the report step writes the
analysis, figures and LaTeX tables next to them.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

from experiments.common.manifest import build_manifest, write_manifest
from experiments.common.resume import ResumableStage, write_json_atomic
from experiments.ablations import protocol as S

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("ablations")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", choices=("smoke", "full"), default="smoke")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--out-dir", type=Path, default=S.DEFAULT_OUT_DIR)
    p.add_argument("--cohorts", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Partition seeds")
    p.add_argument("--arms", nargs="+", default=None, help="Arm ids, e.g. BASE K1 L0")
    p.add_argument("--groups", nargs="+", default=None, choices=S.GROUPS)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-features-per-omic", type=int, default=None)
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--force", action="store_true", help="Discard existing results for this tier")
    p.add_argument("--report-only", action="store_true", help="Skip training; analysis, figures and tables only")
    p.add_argument("--no-report", action="store_true", help="Skip analysis, figures and tables after training")
    return p.parse_args(argv)


def build_cfg(ns: argparse.Namespace) -> S.RunConfig:
    arm_ids = list(ns.arms) if ns.arms else None
    if ns.groups:
        by_group = [a.id for a in S.ARMS if a.group in set(ns.groups)]
        arm_ids = sorted(set(arm_ids or []) | set(by_group), key=[a.id for a in S.ARMS].index)
    arms = [a.id for a in S.canonical_arms(arm_ids)]
    return S.default_run_config(
        ns.tier,
        out_dir=ns.out_dir,
        device=ns.device,
        cohorts=list(ns.cohorts) if ns.cohorts else None,
        seeds=list(ns.seeds) if ns.seeds else None,
        arms=arms,
        epochs=ns.epochs,
        max_features_per_omic=ns.max_features_per_omic,
        force=bool(ns.force),
        run_baselines=not ns.no_baselines,
    )


def check_protocol(cfg: S.RunConfig) -> str:
    """Refuse to mix trees written under a different protocol."""
    phash = S.protocol_hash()
    mp = cfg.stage_out / "manifest.json"
    if mp.is_file() and not cfg.force:
        try:
            prev = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev = {}
        prev_hash = (prev.get("config") or {}).get("protocol_hash") or prev.get("protocol_hash")
        if prev_hash and prev_hash != phash:
            raise SystemExit(
                f"Protocol hash mismatch in {cfg.stage_out} ({prev_hash} != {phash}). "
                "Use a new --out-dir (or --force to discard the old results)."
            )
    return phash


def write_manifest_and_stamp(cfg: S.RunConfig, stage: ResumableStage, phash: str) -> None:
    manifest = build_manifest(
        paper=S.PAPER,
        experiment="ablations",
        config_dict={
            "protocol_version": S.PROTOCOL_VERSION,
            "protocol_hash": phash,
            "tier": cfg.tier,
            "device": cfg.device,
            "arms": cfg.arms,
            "aliases": S.arm_aliases(),
            "n_folds": cfg.n_folds,
            "folds_to_run": cfg.folds_to_run,
            "max_features_per_omic": cfg.max_features_per_omic,
            "epochs_override": cfg.epochs,
            "n_rows": len(stage.rows),
        },
        cohorts=cfg.cohorts,
        modalities=list(S.ASSAYS),
        endpoint=S.ENDPOINT,
        seeds=cfg.seeds,
        folds=list(cfg.folds_to_run),
    )
    write_manifest(str(cfg.stage_out / "manifest.json"), manifest)
    write_json_atomic(
        cfg.stage_out / "completion_stamp.json",
        {
            "protocol_hash": phash,
            "tier": cfg.tier,
            "cohorts": cfg.cohorts,
            "seeds": cfg.seeds,
            "arms": cfg.arms,
            "folds": cfg.folds_to_run,
        },
    )


def run_training(cfg: S.RunConfig) -> None:
    phash = check_protocol(cfg)
    stage = ResumableStage(cfg.stage_out, force=cfg.force)
    # Write the manifest up front so a crashed run still records its protocol.
    write_manifest_and_stamp(cfg, stage, phash)
    curves_root = cfg.stage_out / "curves"
    arms = [S.arm_by_id(a) for a in cfg.arms]

    for cohort in cfg.cohorts:
        logger.info("Loading %s (complete cases, %s)", cohort, ",".join(S.ASSAYS))
        data = S.load_cohort(cohort)
        n = len(data["target"])
        logger.info("%s: n=%d, classes=%d", cohort, n, S.n_classes(data))
        for seed in cfg.seeds:
            if cfg.run_baselines and not all(
                stage.is_done(arm="REF_concat_logit", cohort=cohort, regime=S.MULTI_REGIME,
                              seed=seed, fold=f)
                for f in cfg.folds_to_run
            ):
                try:
                    stage.upsert(S.baseline_rows(cfg, data, cohort=cohort, partition_seed=seed))
                except Exception:  # noqa: BLE001
                    logger.exception("Baselines failed for %s p%s", cohort, seed)
            for arm in arms:
                regimes = list(S.ASSAYS) if arm.unimodal else [S.MULTI_REGIME]
                for regime in regimes:
                    layers = [regime] if arm.unimodal else list(S.ASSAYS)
                    cell_data = S.subset_layers(data, layers)
                    for fold in cfg.folds_to_run:
                        if stage.is_done(arm=arm.id, cohort=cohort, regime=regime,
                                         seed=seed, fold=fold):
                            continue
                        logger.info("cell arm=%s cohort=%s regime=%s p=%s fold=%s",
                                    arm.id, cohort, regime, seed, fold)
                        curves_path = (
                            curves_root / f"{arm.id}_{cohort}_p{seed}_f{fold}.json"
                            if arm.curves else None
                        )
                        try:
                            metrics = S.run_cell(
                                cfg, arm, cell_data, cohort=cohort, layers=layers,
                                partition_seed=seed, fold_idx=fold, curves_path=curves_path,
                            )
                            rows = S.metric_rows(
                                arm=arm, cohort=cohort, regime=regime,
                                partition_seed=seed, fold=fold, metrics=metrics, n=n,
                            )
                            if not any(r["metric"] == "probe_macro_f1" for r in rows):
                                logger.error("No probe metric for %s; recording error", arm.id)
                                rows = []
                        except Exception:  # noqa: BLE001
                            logger.exception("Cell failed: %s %s %s p%s f%s",
                                             arm.id, cohort, regime, seed, fold)
                            rows = []
                        if not rows:
                            rows = S.error_rows(arm_id=arm.id, group=arm.group, cohort=cohort,
                                                regime=regime, partition_seed=seed, fold=fold)
                        stage.upsert(rows)
    write_manifest_and_stamp(cfg, stage, phash)
    n_err = sum(1 for r in stage.rows if r.get("metric") == "error")
    logger.info("Done: %d rows in %s (%d error cells)", len(stage.rows), cfg.stage_out, n_err)


def report(cfg: S.RunConfig) -> None:
    from experiments.ablations import analyze, figures, tables

    analysis_dir = analyze.run(cfg.stage_out)
    figures.run(cfg.stage_out, analysis_dir)
    tables.run(cfg.stage_out, cfg.stage_out / "tables")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ns = parse_args(argv)
    cfg = build_cfg(ns)
    cfg.stage_out.mkdir(parents=True, exist_ok=True)
    if not ns.report_only:
        run_training(cfg)
    if not ns.no_report:
        report(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
