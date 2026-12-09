"""Synthetic benchmark on independent worlds.

A *world* is one call of the frozen generator for a fixed (regime, rho, world
seed) with a fixed total number of rows, so every N, operator and head sees the
same world parameters (projections, class geometry, noise law). Within a world:

- a fixed test set of ``n_test`` rows (seeded permutation) shared by every cell
  and never used for preprocessing, stopping, selection or probe fitting;
- a labelled budget of N rows, a nested prefix of one seeded permutation of the
  remaining pool, split 80/20 (stratified) into fitting and validation rows.

Stages:

- ``synth_worlds``: blocks ``main`` (primary grid), ``init`` (model seeds 43/44),
  ``lr`` (LR sensitivity), ``sup`` (supervised-only backbone) and ``noemb``
  (no type embeddings). ``RunConfig.blocks`` selects a subset.
- ``synth_diag``: the product-argmax diagnostic (A1), arms A-F plus classical
  and oracle references.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from chiomics.data.synth_multimodal import generate_synth_multimodal

from experiments.benchmark.common import (
    CONFIRMATORY_MODEL_SEED,
    EARLY_STOP_PATIENCE_SYNTH,
    PRIMARY_ENDPOINT,
    RunConfig,
    already_complete,
    cell_key,
    checkpoint_metric_rows,
    finish_stage,
    head_type_for,
    is_smoke,
    latent_path,
    metric_rows,
    paper1_fusion_kwargs,
    resume_state,
    run_fusion_fold,
    stage_dir,
)
from experiments.benchmark.frozen_synth import (
    assert_matches_freeze,
    frozen_synth_metadata,
    make_frozen_synth_config,
)

logger = logging.getLogger(__name__)

_LAYER_NAMES = ("rnaseq", "scnv", "methylation", "mutation", "mirna", "rppa")

# ---- Design -----------------------------------------------------------------
N_TEST_FULL = 5000
N_LABELLED_MAX_FULL = 1000
N_GRID_FULL: Tuple[int, ...] = (100, 500, 1000)
RHO_GRID_FULL: Tuple[float, ...] = (0.0, 0.5)
REGIMES_FULL: Tuple[str, ...] = ("redundant", "unique", "synergistic", "mixed")
VAL_FRACTION = 0.2
N_MODALITIES = 3
HEADS: Tuple[str, ...] = ("linear", "mlp")
CONFIRMATORY_WORLD_SEEDS: Tuple[int, ...] = tuple(range(901, 921))
# Seeds used to calibrate the generator; never world seeds.
QUARANTINED_WORLD_SEEDS = frozenset({42, 101, 102, 103, 104, 105, 201, 611})

SENS_RHO = 0.5
SENS_N = 500
INIT_EXTRA_MODEL_SEEDS: Tuple[int, ...] = (43, 44)
LR_SENS_VALUES: Tuple[float, ...] = (3e-5, 3e-4)  # main grid: 1e-4
LR_SENS_FUSIONS: Tuple[str, ...] = (
    "concat",
    "concat_mlp",
    "affine_product_rms",
    "transformer_shared_cls",
)
LR_SENS_REGIMES: Tuple[str, ...] = ("synergistic", "redundant")
SUP_REGIMES: Tuple[str, ...] = ("synergistic", "mixed")
SUP_N: Tuple[int, ...] = (500, 1000)
NOEMB_FUSIONS: Tuple[str, ...] = ("self_attn", "transformer_shared_cls")
NOEMB_REGIMES: Tuple[str, ...] = ("synergistic", "redundant")
ALL_BLOCKS: Tuple[str, ...] = ("main", "init", "lr", "sup", "noemb")

# ---- Smoke tier ---------------------------------------------------------------
N_TEST_SMOKE = 200
N_GRID_SMOKE: Tuple[int, ...] = (64,)
SMOKE_WORLD_SEEDS: Tuple[int, ...] = (801,)

# Supervised-only deterministic backbone: no reconstruction, no KL, task loss,
# stopping, selection and scheduler from epoch 0.
SUPERVISED_ONLY_OVERRIDES: Dict[str, Any] = {
    "variational": False,
    "recon_loss_weight": 0.0,
    "divergence_target_weight": 0.0,
    "cls_warmup_start": 0,
    "cls_warmup_epochs": 0,
    "early_stop_warmup_epochs": 0,
    "selection_respect_warmup": False,
    "scheduler_respect_warmup": False,
}


@dataclasses.dataclass(frozen=True)
class Cell:
    block: str
    regime: str
    rho: float
    n: int
    head: str
    fusion: str
    model_seed: int = CONFIRMATORY_MODEL_SEED
    lr: Optional[float] = None
    supervised_only: bool = False
    type_embedding: bool = True

    @property
    def arm(self) -> str:
        parts = [self.block, self.regime, f"rho{self.rho}", f"n{self.n}", f"head{self.head}"]
        if self.lr is not None:
            parts.append(f"lr{self.lr:g}")
        if self.model_seed != CONFIRMATORY_MODEL_SEED:
            parts.append(f"ms{self.model_seed}")
        return "_".join(parts)


_ARM_RE = re.compile(
    r"^(?P<block>[a-z]+)_(?P<regime>[a-z_]+?)_rho(?P<rho>[0-9.]+)_n(?P<n>\d+)"
    r"_head(?P<head>linear|mlp)(?:_lr(?P<lr>[0-9.e+-]+))?(?:_ms(?P<ms>\d+))?$"
)


def parse_arm(arm: str) -> Optional[Dict[str, Any]]:
    """Inverse of :attr:`Cell.arm` (None if the arm is not a world arm)."""
    m = _ARM_RE.match(str(arm))
    if not m:
        return None
    d = m.groupdict()
    return {
        "block": d["block"],
        "regime": d["regime"],
        "rho": float(d["rho"]),
        "n": int(d["n"]),
        "head": d["head"],
        "lr": float(d["lr"]) if d["lr"] else None,
        "ms": int(d["ms"]) if d["ms"] else None,
    }


def design_cells(
    fusions: Sequence[str],
    *,
    blocks: Iterable[str] = ALL_BLOCKS,
    smoke: bool = False,
) -> List[Cell]:
    """Every (block, regime, rho, N, head, fusion, variant) cell, in run order."""
    blocks = list(blocks)
    unknown = sorted(set(blocks) - set(ALL_BLOCKS))
    if unknown:
        raise ValueError(f"Unknown synth_worlds block(s): {unknown}")
    fusions = list(fusions)
    if smoke:
        return [
            Cell("main", "synergistic", 0.5, N_GRID_SMOKE[0], head, f)
            for head in HEADS
            for f in fusions
        ]
    cells: List[Cell] = []
    if "main" in blocks:
        cells += [
            Cell("main", r, rho, n, h, f)
            for r in REGIMES_FULL
            for rho in RHO_GRID_FULL
            for n in N_GRID_FULL
            for h in HEADS
            for f in fusions
        ]
    if "init" in blocks:
        cells += [
            Cell("init", r, SENS_RHO, SENS_N, h, f, model_seed=ms)
            for ms in INIT_EXTRA_MODEL_SEEDS
            for r in REGIMES_FULL
            for h in HEADS
            for f in fusions
        ]
    if "lr" in blocks:
        cells += [
            Cell("lr", r, SENS_RHO, SENS_N, h, f, lr=lr)
            for lr in LR_SENS_VALUES
            for r in LR_SENS_REGIMES
            for h in HEADS
            for f in fusions
            if f in LR_SENS_FUSIONS
        ]
    if "sup" in blocks:
        cells += [
            Cell("sup", r, SENS_RHO, n, h, f, supervised_only=True)
            for r in SUP_REGIMES
            for n in SUP_N
            for h in HEADS
            for f in fusions
        ]
    if "noemb" in blocks:
        cells += [
            Cell("noemb", r, SENS_RHO, n, h, f, type_embedding=False)
            for r in NOEMB_REGIMES
            for n in N_GRID_FULL
            for h in HEADS
            for f in fusions
            if f in NOEMB_FUSIONS
        ]
    return cells


# ---- Worlds and splits --------------------------------------------------------
def world_sizes(smoke: bool) -> Tuple[int, int]:
    """(n_test, n_labelled_max) for the tier."""
    if smoke:
        return N_TEST_SMOKE, max(N_GRID_SMOKE)
    return N_TEST_FULL, N_LABELLED_MAX_FULL


def check_world_seeds(seeds: Sequence[int]) -> None:
    bad = sorted(set(int(s) for s in seeds) & QUARANTINED_WORLD_SEEDS)
    if bad:
        raise ValueError(f"Quarantined generator seeds cannot be world seeds: {bad}")


def make_world(
    *,
    regime: str,
    rho: float,
    world_seed: int,
    tier: str,
    n_total: int,
    synergy_label_mode: Optional[str] = None,
):
    """Draw one world. ``synergy_label_mode`` overrides the freeze (A1 only)."""
    synth_cfg = make_frozen_synth_config(
        regime=regime,
        n_samples=int(n_total),
        seed=int(world_seed),
        rho=float(rho),
        n_modalities=N_MODALITIES,
        tier=tier,
    )
    if synergy_label_mode is None:
        assert_matches_freeze(synth_cfg)
    else:
        synth_cfg = dataclasses.replace(synth_cfg, synergy_label_mode=synergy_label_mode)
    return generate_synth_multimodal(synth_cfg), synth_cfg


def world_partition(world_seed: int, n_total: int, n_test: int) -> Tuple[np.ndarray, np.ndarray]:
    """(test rows, labelled pool in nesting order) for one world."""
    order = np.random.default_rng(int(world_seed) * 1_000_003 + 17).permutation(n_total)
    return np.sort(order[:n_test]), order[n_test:]


def budget_split(
    pool: np.ndarray, y: np.ndarray, n: int, world_seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Nested labelled budget (first ``n`` of ``pool``) split 80/20 stratified."""
    if n > len(pool):
        raise ValueError(f"N={n} exceeds labelled pool {len(pool)}")
    budget = pool[:n]
    yb = y[budget]
    _, counts = np.unique(yb, return_counts=True)
    stratify = yb if (len(counts) > 1 and counts.min() >= 2) else None
    fit, val = train_test_split(
        budget,
        test_size=VAL_FRACTION,
        stratify=stratify,
        random_state=int(world_seed) * 31 + int(n),
    )
    return np.sort(fit), np.sort(val)


def world_aligned(ds, fit: np.ndarray, val: np.ndarray, test: np.ndarray) -> Dict[str, Any]:
    """Aligned dict restricted to fit + val + test rows with explicit positions."""
    rows = np.concatenate([fit, val, test])
    layers = list(_LAYER_NAMES[:N_MODALITIES])
    out: Dict[str, Any] = {}
    for i, name in enumerate(layers):
        block = ds.omics[f"omic_{i}"].iloc[rows].copy()
        block.columns = [f"{name}_{j}" for j in range(block.shape[1])]
        out[name] = block
    y = ds.y.iloc[rows].rename(PRIMARY_ENDPOINT)
    out["targets"] = {PRIMARY_ENDPOINT: y, "y": y}
    out["target"] = y
    n_fit, n_val = len(fit), len(val)
    out["split_positions"] = {
        "train": np.arange(0, n_fit),
        "val": np.arange(n_fit, n_fit + n_val),
        "test": np.arange(n_fit + n_val, len(rows)),
    }
    return out


def cell_overrides(cell: Cell, cfg: RunConfig) -> Tuple[RunConfig, Dict[str, Any]]:
    """(cfg with the cell's model seed, extra training overrides)."""
    run_cfg = dataclasses.replace(cfg, model_seed=int(cell.model_seed))
    extra: Dict[str, Any] = {
        "split_mode": "explicit",
        "cv_splits": 1,
        "early_stop_patience": int(EARLY_STOP_PATIENCE_SYNTH),
        "head_type": head_type_for(cell.head),
        "evaluate_mlp_probe": True,
        "fusion_kwargs": paper1_fusion_kwargs(
            cell.fusion,
            model_seed=int(cell.model_seed),
            type_embedding=cell.type_embedding,
        ),
    }
    if cell.lr is not None:
        extra["learning_rate"] = float(cell.lr)
    if cell.supervised_only:
        extra.update(SUPERVISED_ONLY_OVERRIDES)
    return run_cfg, extra


def _world_seeds(cfg: RunConfig, smoke: bool) -> List[int]:
    if cfg.world_seeds:
        seeds = [int(s) for s in cfg.world_seeds]
    else:
        seeds = list(SMOKE_WORLD_SEEDS if smoke else CONFIRMATORY_WORLD_SEEDS)
    check_world_seeds(seeds)
    return seeds


def run(cfg: RunConfig) -> None:
    experiment = "synth_worlds"
    stage_out = stage_dir(cfg.out_dir, experiment, cfg.tier)
    if already_complete(stage_out, force=cfg.force, cfg=cfg):
        logger.info("Skipping %s/%s (already complete)", experiment, cfg.tier)
        return
    smoke = is_smoke(cfg)
    blocks = list(cfg.blocks) if cfg.blocks else list(ALL_BLOCKS)
    cells = design_cells(cfg.fusions, blocks=blocks, smoke=smoke)
    seeds = _world_seeds(cfg, smoke)
    n_test, n_max = world_sizes(smoke)
    n_total = n_test + n_max
    rows, done = resume_state(stage_out, force=cfg.force)

    by_world: Dict[Tuple[str, float], List[Cell]] = {}
    for c in cells:
        by_world.setdefault((c.regime, c.rho), []).append(c)

    for (regime, rho), world_cells in by_world.items():
        for seed in seeds:
            todo = [
                c for c in world_cells
                if cell_key(c.arm, "synth", c.fusion, 0, seed, model_seed=c.model_seed)
                not in done
            ]
            if not todo:
                continue
            ds, _ = make_world(
                regime=regime, rho=rho, world_seed=seed, tier=cfg.tier, n_total=n_total
            )
            y_all = ds.y.to_numpy().astype(int)
            test, pool = world_partition(seed, n_total, n_test)
            splits: Dict[int, Dict[str, Any]] = {}
            for c in todo:
                if c.n not in splits:
                    fit, val = budget_split(pool, y_all, c.n, seed)
                    splits[c.n] = world_aligned(ds, fit, val, test)
                data = splits[c.n]
                run_cfg, extra = cell_overrides(c, cfg)
                extra["latents_path"] = latent_path(
                    stage_out, arm=c.arm, cohort="synth", fusion=c.fusion, fold=0,
                    seed=seed, model_seed=c.model_seed,
                )
                logger.info(
                    "synth_worlds block=%s regime=%s rho=%s n=%s head=%s fusion=%s "
                    "world=%s model_seed=%s",
                    c.block, regime, rho, c.n, c.head, c.fusion, seed, c.model_seed,
                )
                try:
                    metrics, _cap = run_fusion_fold(
                        cfg=run_cfg,
                        data_aligned=data,
                        projects=["synth"],
                        layers=list(_LAYER_NAMES[:N_MODALITIES]),
                        fusion_type=c.fusion,
                        seed=seed,
                        fold_idx=0,
                        outcome=PRIMARY_ENDPOINT,
                        output_dim=3,
                        task_type="multiclass",
                        extra_overrides=extra,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Cell failed: %s", exc)
                    metrics = {"error": 1.0}
                checkpoint_metric_rows(
                    stage_out,
                    rows,
                    done,
                    metric_rows(
                        experiment=experiment,
                        arm=c.arm,
                        fusion=c.fusion,
                        cohort="synth",
                        regime=regime,
                        endpoint=PRIMARY_ENDPOINT,
                        fold=0,
                        seed=seed,
                        metrics=metrics,
                        n=int(c.n),
                        split_seed=seed,
                        model_seed=c.model_seed,
                        partition_seed=seed,
                    ),
                )
    finish_stage(
        stage_out,
        rows,
        cfg=cfg,
        experiment=experiment,
        modalities=list(_LAYER_NAMES[:N_MODALITIES]),
        extra_config={
            "blocks": blocks,
            "world_seeds": seeds,
            "n_test": n_test,
            "n_labelled_max": n_max,
            "val_fraction": VAL_FRACTION,
            "n_meaning": "labelled budget (fit + validation)",
            **frozen_synth_metadata(),
        },
    )
    logger.info("Wrote %d rows to %s", len(rows), stage_out)


# ---- A1: product-argmax diagnostic -----------------------------------------
DIAG_FUSIONS: Tuple[str, ...] = ("concat_mlp", "lowrank_bilinear", "transformer_shared_cls")
DIAG_WORLD_SEEDS: Tuple[int, ...] = (801, 802, 803)
DIAG_N = 1000
DIAG_ARMS: Dict[str, Dict[str, Any]] = {
    "A_det_sup": {**SUPERVISED_ONLY_OVERRIDES},
    "B_det_ae": {
        **SUPERVISED_ONLY_OVERRIDES,
        "recon_loss_weight": 1.0,
    },
    "C_var_norecon_nokl": {
        **SUPERVISED_ONLY_OVERRIDES,
        "variational": True,
    },
    "D_var_kl_norecon": {
        **SUPERVISED_ONLY_OVERRIDES,
        "variational": True,
        "divergence_target_weight": 0.1,
    },
    "E_xvae_joint": {
        "cls_warmup_start": 0,
        "cls_warmup_epochs": 0,
        "early_stop_warmup_epochs": 0,
        "selection_respect_warmup": False,
        "scheduler_respect_warmup": False,
    },
    "F_xvae_vae_first": {},
}


def _classical_reference_rows(ds, fit, test) -> Dict[str, Dict[str, float]]:
    """RBF-SVM / GBM on raw features and on the true factors (oracle)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    y = ds.y.to_numpy().astype(int)
    raw = np.hstack([ds.omics[f"omic_{i}"].to_numpy() for i in range(N_MODALITIES)])
    factors = np.hstack([np.asarray(z) for z in ds.z_unique[:2]])
    out: Dict[str, Dict[str, float]] = {}
    for name, X in (("raw", raw), ("oracle_factors", factors)):
        for model_name, model in (
            ("rbf", make_pipeline(StandardScaler(), SVC(kernel="rbf"))),
            ("gbm", HistGradientBoostingClassifier(random_state=0)),
        ):
            model.fit(X[fit], y[fit])
            pred = model.predict(X[test])
            out[f"classical_{model_name}_{name}"] = {
                "macro_f1": float(f1_score(y[test], pred, average="macro")),
            }
    return out


def run_diag(cfg: RunConfig) -> None:
    experiment = "synth_diag"
    stage_out = stage_dir(cfg.out_dir, experiment, cfg.tier)
    if already_complete(stage_out, force=cfg.force, cfg=cfg):
        logger.info("Skipping %s/%s (already complete)", experiment, cfg.tier)
        return
    smoke = is_smoke(cfg)
    seeds = [int(s) for s in (cfg.world_seeds or (SMOKE_WORLD_SEEDS if smoke else DIAG_WORLD_SEEDS))]
    check_world_seeds(seeds)
    n_test, _ = world_sizes(smoke)
    n_lab = N_GRID_SMOKE[0] if smoke else DIAG_N
    n_total = n_test + n_lab
    fusions = [f for f in cfg.fusions if f in DIAG_FUSIONS] or list(DIAG_FUSIONS)
    rows, done = resume_state(stage_out, force=cfg.force)
    for seed in seeds:
        ds, _ = make_world(
            regime="synergistic", rho=0.5, world_seed=seed, tier=cfg.tier,
            n_total=n_total, synergy_label_mode="product_argmax",
        )
        y_all = ds.y.to_numpy().astype(int)
        test, pool = world_partition(seed, n_total, n_test)
        fit, val = budget_split(pool, y_all, n_lab, seed)
        data = world_aligned(ds, fit, val, test)
        refs = _classical_reference_rows(ds, fit, test)
        for ref_name, metrics in refs.items():
            if cell_key("diag_ref", "synth", ref_name, 0, seed) in done:
                continue
            checkpoint_metric_rows(
                stage_out, rows, done,
                metric_rows(
                    experiment=experiment, arm="diag_ref", fusion=ref_name,
                    cohort="synth", regime="synergistic_product_argmax",
                    endpoint=PRIMARY_ENDPOINT, fold=0, seed=seed, metrics=metrics,
                    n=n_lab, split_seed=seed, partition_seed=seed,
                ),
            )
        for arm, arm_over in DIAG_ARMS.items():
            for fusion in fusions:
                if cell_key(arm, "synth", fusion, 0, seed) in done:
                    continue
                cell = Cell("diag", "synergistic", 0.5, n_lab, "linear", fusion)
                run_cfg, extra = cell_overrides(cell, cfg)
                extra.update(arm_over)
                extra["evaluate_modality_probes"] = True
                extra["latents_path"] = latent_path(
                    stage_out, arm=arm, cohort="synth", fusion=fusion, fold=0,
                    seed=seed, model_seed=run_cfg.model_seed,
                )
                logger.info("synth_diag arm=%s fusion=%s world=%s", arm, fusion, seed)
                try:
                    metrics, _cap = run_fusion_fold(
                        cfg=run_cfg, data_aligned=data, projects=["synth"],
                        layers=list(_LAYER_NAMES[:N_MODALITIES]), fusion_type=fusion,
                        seed=seed, fold_idx=0, outcome=PRIMARY_ENDPOINT,
                        output_dim=3, task_type="multiclass", extra_overrides=extra,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Diag cell failed: %s", exc)
                    metrics = {"error": 1.0}
                checkpoint_metric_rows(
                    stage_out, rows, done,
                    metric_rows(
                        experiment=experiment, arm=arm, fusion=fusion, cohort="synth",
                        regime="synergistic_product_argmax", endpoint=PRIMARY_ENDPOINT,
                        fold=0, seed=seed, metrics=metrics, n=n_lab, split_seed=seed,
                        partition_seed=seed,
                    ),
                )
    finish_stage(
        stage_out, rows, cfg=cfg, experiment=experiment,
        modalities=list(_LAYER_NAMES[:N_MODALITIES]),
        extra_config={
            "world_seeds": seeds, "n_test": n_test, "n_labelled": n_lab,
            "arms": list(DIAG_ARMS), "synergy_label_mode": "product_argmax",
        },
    )
    logger.info("Wrote %d rows to %s", len(rows), stage_out)
