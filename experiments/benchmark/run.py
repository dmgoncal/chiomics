"""Run one or more stages of the intermediate-fusion benchmark.

  python -m experiments.benchmark.run --tier smoke --stage synth_worlds --device cuda
  python -m experiments.benchmark.run --tier full --stage all --device cuda --out-dir outputs/benchmark
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

from experiments.benchmark import external, real, subtype, synth
from experiments.benchmark.common import (
    DEFAULT_OUT_DIR,
    RunConfig,
    default_folds,
    default_max_features,
    default_seeds,
    select_cohorts,
    select_fusions,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("benchmark")

STAGES = {
    "synth_worlds": synth.run,
    "synth_diag": synth.run_diag,
    "subtype": subtype.run,
    "real_mech": real.run_mech,
    "subtype_sup": real.run_sup,
    "external": external.run,
    "external_cc": external.run_cc,
    "external_sens": external.run_sens,
    "external_sens_cc": external.run_sens_cc,
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", choices=("smoke", "full"), default="smoke",
                   help="smoke: minutes-scale check; full: the paper's protocol.")
    p.add_argument("--stage", choices=(*STAGES, "all"), default="synth_worlds")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Partition seeds.")
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--cohorts", type=str, nargs="+", default=None)
    p.add_argument("--fusions", type=str, nargs="+", default=None)
    p.add_argument("--max-features-per-omic", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--world-seeds", type=int, nargs="+", default=None,
                   help="Synthetic world seeds (default: 901-920 full, 801 smoke).")
    p.add_argument("--blocks", type=str, nargs="+", default=None,
                   help="synth_worlds blocks: main init lr sup noemb (default: all).")
    p.add_argument("--force", action="store_true", help="Delete and rerun the stage.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    cfg = RunConfig(
        tier=args.tier,
        out_dir=out_dir,
        device=args.device,
        seeds=list(args.seeds) if args.seeds else default_seeds(args.tier),
        n_folds=int(args.folds) if args.folds else default_folds(args.tier),
        cohorts=list(args.cohorts) if args.cohorts else select_cohorts(args.tier),
        fusions=list(args.fusions) if args.fusions else select_fusions(args.tier),
        max_features_per_omic=(
            int(args.max_features_per_omic)
            if args.max_features_per_omic is not None
            else default_max_features(args.tier)
        ),
        force=bool(args.force),
        epochs=args.epochs,
        world_seeds=list(args.world_seeds) if args.world_seeds else None,
        blocks=list(args.blocks) if args.blocks else None,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    logger.info("tier=%s stages=%s cohorts=%s device=%s out_dir=%s",
                cfg.tier, stages, cfg.cohorts, cfg.device, cfg.out_dir)
    for name in stages:
        logger.info("=== stage %s ===", name)
        STAGES[name](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
