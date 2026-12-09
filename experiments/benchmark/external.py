"""External references (DIABLO, MOFA+, simple models). Context only, never ranked.

- ``external``: the R-main patients (all labelled);
- ``external_cc``: the R-mech complete cases, same partitions and folds;
- ``external_sens`` and ``external_sens_cc``: simple references only, with the
  wider logistic penalty grid.

Resumable per (cohort, method, partition). DIABLO and MOFA+ folds run in worker
processes (``TIER2_WORKERS``, default 8); only the main process writes results.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any, Dict, List

import pandas as pd

from experiments.benchmark import references
from chiomics.baselines.prep import fold_preprocessed_blocks, labeled_indices_and_y
from chiomics.baselines.simple import modality_presence
from chiomics.data.subtypes import cohort_modalities

from experiments.common.results import tidy_row
from experiments.benchmark.common import (
    PAPER,
    PRIMARY_ENDPOINT,
    RunConfig,
    already_complete,
    cell_key,
    checkpoint_metric_rows,
    finish_stage,
    is_smoke,
    load_real_aligned,
    resume_state,
    stage_dir,
)

logger = logging.getLogger(__name__)

VAL_RATIO = 0.25
POOL_METHODS = ("diablo", "mofa")


def _workers() -> int:
    return int(os.environ.get("TIER2_WORKERS", "8"))


def _tidy(experiment: str, cohort: str, method: str, rec: Dict[str, Any], model_seed: int):
    return tidy_row(
        paper=PAPER, experiment=experiment, arm=rec["arm"], family="external_tier2",
        fusion=method, cohort=cohort, regime="tier2", endpoint=PRIMARY_ENDPOINT,
        fold=rec.get("fold"), seed=rec["seed"], metric=rec["metric"], value=rec["value"],
        n=rec.get("n"), split_seed=rec["seed"], model_seed=model_seed,
        partition_seed=rec["seed"],
    )


def _marker(experiment: str, cohort: str, method: str, seed: int, model_seed: int):
    return _tidy(experiment, cohort, method,
                 {"arm": "tier2", "fold": 0, "seed": seed, "metric": "complete",
                  "value": 1.0}, model_seed)


def _save_settings(path, records: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    frame = pd.DataFrame(records)
    if path.is_file():
        frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
        frame = frame.drop_duplicates(["cohort", "method", "partition", "fold"], keep="last")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _run(cfg: RunConfig, experiment: str, *, missing_values: bool,
         logit_cs=None) -> None:
    stage_out = stage_dir(cfg.out_dir, experiment, cfg.tier)
    if already_complete(stage_out, force=cfg.force, cfg=cfg):
        logger.info("Skipping %s/%s", experiment, cfg.tier)
        return
    rows, done = resume_state(stage_out, force=cfg.force)
    seeds = [int(s) for s in cfg.seeds]
    feat_cap = int(cfg.max_features_per_omic or 0)
    sens = logit_cs is not None
    methods = ("simple", *POOL_METHODS) if not (is_smoke(cfg) or sens) else ("simple",)
    failures: List[str] = []

    def todo(method: str, cohort: str, seed: int) -> bool:
        return cell_key("tier2", cohort, method, 0, seed) not in done

    for cohort in cfg.cohorts:
        if not any(todo(m, cohort, s) for m in methods for s in seeds):
            continue
        layers = list(cohort_modalities(cohort))
        data = load_real_aligned(cohort, layers, targets=(PRIMARY_ENDPOINT,),
                                 missing_values=missing_values)
        labeled_idx, y = labeled_indices_and_y(data)
        present = modality_presence(data, layers, labeled_idx)
        logger.info("%s %s: %d patients", experiment, cohort, len(y))
        common = {"model_seed": int(cfg.model_seed)}

        for seed in seeds:
            if "simple" in methods and todo("simple", cohort, seed):
                recs = references.simple_rows(
                    data, layers, n_folds=cfg.n_folds, seed=seed,
                    max_features_per_omic=feat_cap, val_ratio=VAL_RATIO,
                    logit_cs=logit_cs, **common)
                new = [_tidy(experiment, cohort, "simple", r, cfg.model_seed) for r in recs]
                new.append(_marker(experiment, cohort, "simple", seed, cfg.model_seed))
                checkpoint_metric_rows(stage_out, rows, done, new)
                logger.info("%s %s simple partition=%s done", experiment, cohort, seed)

        todo_pool = [(s, m) for s in seeds for m in POOL_METHODS
                     if m in methods and todo(m, cohort, s)]
        if not todo_pool:
            continue
        parts: Dict[Any, Dict[int, Any]] = {}

        def collect(future_map, finished):
            for fut in finished:
                seed, method, fold = future_map.pop(fut)
                try:
                    recs, setting = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.error("%s %s %s partition=%s fold=%s failed: %s", experiment,
                                 cohort, method, seed, fold, exc)
                    failures.append(f"{cohort}/{method}/{seed}/{fold}")
                    continue
                slot = parts.setdefault((seed, method), {})
                slot[fold] = (recs, setting)
                logger.info("%s %s %s partition=%s fold=%s %s", experiment, cohort, method,
                            seed, fold, setting)
                if len(slot) == cfg.n_folds:
                    new = [_tidy(experiment, cohort, method, r, cfg.model_seed)
                           for f in sorted(slot) for r in slot[f][0]]
                    new.append(_marker(experiment, cohort, method, seed, cfg.model_seed))
                    _save_settings(stage_out / "selected_settings.csv", [
                        {"cohort": cohort, "method": method, "partition": seed, "fold": f,
                         "setting": slot[f][1]} for f in sorted(slot)])
                    checkpoint_metric_rows(stage_out, rows, done, new)

        with ProcessPoolExecutor(max_workers=_workers()) as pool:
            future_map: Dict[Any, Any] = {}
            for seed in seeds:
                wanted = [m for m in POOL_METHODS if (seed, m) in todo_pool]
                if not wanted:
                    continue
                splits = references.fit_val_test_folds(y, cfg.n_folds, seed, VAL_RATIO)
                for fold, split in enumerate(splits):
                    blocks = fold_preprocessed_blocks(
                        data, layers, labeled_idx=labeled_idx, train_pos=split[0],
                        max_features_per_omic=feat_cap)
                    for method in wanted:
                        fut = pool.submit(references.fold_rows, method, blocks, present, y,
                                          split, layers, fold=fold, seed=seed, **common)
                        future_map[fut] = (seed, method, fold)
                    while len(future_map) >= 2 * _workers():
                        finished, _ = wait(future_map, return_when=FIRST_COMPLETED)
                        collect(future_map, finished)
            while future_map:
                finished, _ = wait(future_map, return_when=FIRST_COMPLETED)
                collect(future_map, finished)

    if failures:
        raise RuntimeError(f"{experiment}: {len(failures)} fold(s) failed: {failures[:20]}")
    finish_stage(stage_out, rows, cfg=cfg, experiment=experiment,
                 extra_config={"missing_values": bool(missing_values),
                               "logit_cs": list(logit_cs) if sens else None})


def run(cfg: RunConfig) -> None:
    """R-main patients."""
    _run(cfg, "external", missing_values=True)


def run_cc(cfg: RunConfig) -> None:
    """Complete cases (the R-mech patients)."""
    _run(cfg, "external_cc", missing_values=False)


def run_sens(cfg: RunConfig) -> None:
    """Penalty-grid sensitivity, simple references only, R-main patients."""
    _run(cfg, "external_sens", missing_values=True, logit_cs=references.SENS_LOGIT_CS)


def run_sens_cc(cfg: RunConfig) -> None:
    """Penalty-grid sensitivity, simple references only, complete cases."""
    _run(cfg, "external_sens_cc", missing_values=False,
         logit_cs=references.SENS_LOGIT_CS)
