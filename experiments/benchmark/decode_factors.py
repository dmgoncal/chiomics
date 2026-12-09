"""Descriptive factor decoding on synthetic latents.

For every synthetic fit, probe the saved fused latent ``z`` for the generator's
known factors. This separates "fusion lost a factor" from "fusion kept the
factors but did not compute their interaction". Probes are fitted on the fitting
observations and scored on the world's test set. Descriptive only: no test, no
operator ranking, no estimand.

Targets:

- synergistic: the categorical factors ``a`` (first view) and ``b`` (second), with
  ``y = (a + b) mod 3`` — macro-F1;
- mixed: the continuous factor behind the interaction views — R²;
- every regime: the shared nuisance factor (ρ > 0) and each view's private
  nuisance factor (ρ < 1) — R².

  python -m experiments.benchmark.decode_factors --out-dir <OUT> --jobs 8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from chiomics.learning.evaluate import (
    MLP_PROBE_ALPHA,
    MLP_PROBE_HIDDEN,
    MLP_PROBE_RANDOM_STATE,
    evaluate_linear_probe_train_test,
    evaluate_mlp_probe_train_test,
)

from experiments.benchmark import synth as sw
from experiments.benchmark.common import latent_path
from experiments.benchmark.analyze import estimate

logger = logging.getLogger(__name__)

RIDGE_ALPHAS = np.logspace(-3, 3, 13)
GROUP = ["block", "regime", "rho", "n", "head", "fusion", "factor", "probe", "metric"]


def factor_targets(ds, regime: str, rho: float) -> Dict[str, Tuple[str, np.ndarray]]:
    """``name -> (kind, values over all world rows)`` for the factors present in x."""
    out: Dict[str, Tuple[str, np.ndarray]] = {}
    if regime == "synergistic":
        a, b = ds.synergy_factors
        out["factor_a"] = ("class", np.asarray(a))
        out["factor_b"] = ("class", np.asarray(b))
    if regime == "mixed":
        out["mixed_factor"] = ("continuous", np.asarray(ds.z_unique[0]))
    if rho > 0:
        out["shared"] = ("continuous", np.asarray(ds.z_shared))
    if rho < 1:
        for m, z in enumerate(ds.z_background):
            out[f"private_view{m}"] = ("continuous", np.asarray(z))
    return out


def _regression_r2(z_fit, t_fit, z_test, t_test) -> Dict[str, float]:
    models = {
        "linear": RidgeCV(alphas=RIDGE_ALPHAS),
        "mlp": MLPRegressor(
            hidden_layer_sizes=(MLP_PROBE_HIDDEN,), alpha=MLP_PROBE_ALPHA,
            max_iter=500, random_state=MLP_PROBE_RANDOM_STATE,
        ),
    }
    out = {}
    for name, model in models.items():
        fitted = make_pipeline(StandardScaler(), model).fit(z_fit, t_fit)
        out[name] = float(r2_score(t_test, fitted.predict(z_test)))
    return out


def decode_cell(latents, ds, regime: str, rho: float) -> List[Dict[str, Any]]:
    """Factor scores for one latent dump against its regenerated world."""
    pos = {s: ds.y.index.get_indexer(latents[f"ids_{s}"]) for s in ("fit", "test")}
    y_all = ds.y.to_numpy().astype(int)
    classes = latents["class_names"].astype(float).astype(int)
    for split, p in pos.items():
        if (p < 0).any() or not np.array_equal(classes[latents[f"y_{split}"]], y_all[p]):
            raise ValueError(f"Latent dump does not match the regenerated world ({split})")
    z_fit, z_test = latents["z_fit"], latents["z_test"]
    rows: List[Dict[str, Any]] = []
    targets = {"label": ("class", y_all), **factor_targets(ds, regime, rho)}
    for factor, (kind, values) in targets.items():
        t_fit, t_test = values[pos["fit"]], values[pos["test"]]
        if kind == "class":
            scores = {
                "linear": evaluate_linear_probe_train_test(
                    z_fit, t_fit, z_test, t_test, prefix="p")["p_f1"],
                "mlp": evaluate_mlp_probe_train_test(
                    z_fit, t_fit, z_test, t_test, prefix="p")["p_f1"],
            }
            metric = "macro_f1"
        else:
            scores = _regression_r2(z_fit, t_fit, z_test, t_test)
            metric = "r2"
        rows += [
            {"factor": factor, "probe": probe, "metric": metric, "value": float(v)}
            for probe, v in scores.items()
        ]
    return rows


def _decode_world(
    stage_out: Path, tier: str, regime: str, rho: float, seed: int,
    cells: pd.DataFrame,
) -> List[Dict[str, Any]]:
    n_test, n_max = sw.world_sizes(tier == "smoke")
    ds, _ = sw.make_world(
        regime=regime, rho=rho, world_seed=seed, tier=tier, n_total=n_test + n_max
    )
    rows: List[Dict[str, Any]] = []
    for c in cells.itertuples():
        path = Path(latent_path(
            stage_out, arm=c.arm, cohort="synth", fusion=c.fusion, fold=0,
            seed=seed, model_seed=c.model_seed,
        ))
        if not path.is_file():
            logger.warning("Missing latent dump: %s", path.name)
            continue
        with np.load(path) as latents:
            scores = decode_cell(latents, ds, regime, rho)
        key = {"arm": c.arm, "block": c.block, "regime": regime, "rho": rho, "n": c.n,
               "head": c.head, "fusion": c.fusion, "seed": seed,
               "model_seed": c.model_seed}
        rows += [{**key, **s} for s in scores]
    return rows


def cell_table(stage_out: Path, blocks: Sequence[str]) -> pd.DataFrame:
    """One row per completed synthetic fit in the requested blocks."""
    df = pd.read_csv(stage_out / "results.csv")
    df = df[df["metric"] == "macro_f1"][["arm", "fusion", "seed", "model_seed"]]
    df = df.drop_duplicates()
    meta = pd.DataFrame([sw.parse_arm(a) or {} for a in df["arm"]], index=df.index)
    df = df.join(meta[["block", "regime", "rho", "n", "head"]])
    return df[df["block"].isin(list(blocks))]


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean over worlds with a 95% t-interval."""
    out = []
    for key, grp in rows.groupby(GROUP):
        per_world = grp.groupby("seed")["value"].mean().to_numpy()
        est = estimate(per_world)
        out.append({**dict(zip(GROUP, key)), "mean": float(per_world.mean()),
                    "ci95_lo": est["ci95_lo"], "ci95_hi": est["ci95_hi"],
                    "n_units": est["n_units"]})
    return pd.DataFrame(out)


def run(
    out_dir: Path, *, tier: str = "full", blocks: Sequence[str] = ("main",),
    jobs: int = 1, dest: Optional[Path] = None,
) -> pd.DataFrame:
    stage_out = Path(out_dir) / "synth_worlds" / tier
    dest = dest or Path(out_dir) / "analysis" / tier
    cells = cell_table(stage_out, blocks)
    if cells.empty:
        raise ValueError(f"No completed cells for blocks {list(blocks)} in {stage_out}")
    groups = cells.groupby(["regime", "rho", "seed"])
    results = Parallel(n_jobs=jobs)(
        delayed(_decode_world)(stage_out, tier, regime, float(rho), int(seed), grp)
        for (regime, rho, seed), grp in groups
    )
    rows = pd.DataFrame([r for chunk in results for r in chunk])
    dest.mkdir(parents=True, exist_ok=True)
    rows.to_csv(dest / "factor_decoding.csv", index=False)
    summary = summarize(rows)
    summary.to_csv(dest / "factor_summary.csv", index=False)
    logger.info("Decoded %d cells into %s", rows.drop_duplicates(
        ["arm", "fusion", "seed", "model_seed"]).shape[0], dest)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tier", default="full", choices=("smoke", "full"))
    p.add_argument("--blocks", nargs="+", default=["main"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--dest", type=Path, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    run(args.out_dir, tier=args.tier, blocks=args.blocks, jobs=args.jobs, dest=args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
