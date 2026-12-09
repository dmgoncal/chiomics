"""Adapter from experiment cells to the ``chiomics`` training pipeline."""

from __future__ import annotations

import uuid
from argparse import Namespace
from typing import Any, Dict, List, Optional

from chiomics.common.config import parse_args
from chiomics.common.distributed import RuntimeContext
from chiomics.learning.utils import run_single_fold

_CLI_BOOLS = (
    "variational",
    "classification",
    "missing_values",
    "serialize",
    "denoising",
    "expose_modality_presence",
)
_CLI_VALUES = ("epochs", "batch_size", "cv_splits", "latent", "task_type", "output_dim")


def build_deep_args(**overrides: Any) -> Namespace:
    """Training arguments from ``parse_args`` on a synthetic command line.

    Flags with CLI post-processing go through argv; every other override is set
    on the parsed namespace.
    """
    projects = overrides.pop("projects", ["brca"])
    layers = overrides.pop("layers", ["rnaseq"])
    if isinstance(projects, str):
        projects = [projects]
    if isinstance(layers, str):
        layers = [layers]
    argv: List[str] = ["-p", *map(str, projects), "-l", *map(str, layers)]
    seed = overrides.pop("seed", None)
    if seed is not None:
        argv.extend(["-s", str(int(seed))])
    for key in _CLI_BOOLS:
        if key in overrides:
            argv.extend([f"--{key}", str(bool(overrides.pop(key)))])
    for key in _CLI_VALUES:
        if key in overrides:
            argv.extend([f"--{key}", str(overrides.pop(key))])
    if "outcome" in overrides:
        outcome = overrides.pop("outcome")
        argv.extend(["-o", *map(str, [outcome] if isinstance(outcome, str) else outcome)])
    args = parse_args(argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _with_target(data_aligned: Dict[str, Any], args: Namespace) -> Dict[str, Any]:
    """Shallow copy of the aligned data with ``target`` set from ``args.outcome``."""
    data = dict(data_aligned)
    if data.get("target") is None:
        outcome = args.outcome[0] if isinstance(args.outcome, (list, tuple)) else args.outcome
        data["target"] = data["targets"][outcome]
    if getattr(args, "task_type", "") == "survival":
        time_col = getattr(args, "survival_time_col", "overall_survival")
        if time_col in data.get("targets", {}):
            data["survival_time"] = data["targets"][time_col]
    return data


def run_deep_fold(
    args: Namespace,
    data_aligned: Dict[str, Any],
    fold_idx: int,
    device: Any,
    *,
    unique_run_id: Optional[str] = None,
    epoch_callback: Any = None,
) -> Any:
    """Train and evaluate one fold with ``run_single_fold``."""
    runtime = RuntimeContext(device=device, parallelism="single", rank=0, local_rank=0, world_size=1)
    run_id = unique_run_id or f"exp_{getattr(args, 'seed', 0)}_{uuid.uuid4().hex[:8]}"
    cv_splits = int(getattr(args, "cv_splits", 1) or 1)
    return run_single_fold(
        runtime, _with_target(data_aligned, args), args, int(fold_idx), device, run_id, cv_splits,
        epoch_callback=epoch_callback,
    )
