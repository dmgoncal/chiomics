"""Illustrative UMAPs of the saved fused latents.

Qualitative only. The cells shown are fixed: synthetic world 901, rho 0.5, N = 1000,
model seed 42; real data partition 701, fold 0, linear head. Each panel is its
own UMAP of **test** latents, so distances and positions are not comparable
across panels.

Figures:

- ``umap_synth_<regime>``: four operators (columns) coloured by the label and, on
  the synergistic regime, by the two factors (rows);
- ``umap_placement``: the matched pair A (``z`` after ``G``) and B (``z`` before
  ``G``) with the same colourings;
- ``umap_synth_all_<regime>``: all operators, coloured by the label;
- ``umap_real_<cohort>``: all operators, coloured by molecular subtype.

  python -m experiments.benchmark.umaps --out-dir <OUT>
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from chiomics.data.subtypes import resolve_molecular_subtype
from experiments.benchmark import synth as sw
from experiments.benchmark.common import (
    PAPER1_FUSIONS,
    RANKED_COHORTS,
    latent_path,
    primary_arm,
)
from experiments.benchmark.figures import (
    INK,
    MUTED,
    OPERATOR_STYLE,
)

WORLD_SEED = 901
SYNTH_RHO = 0.5
SYNTH_N = 1000
REAL_PARTITION = 701
REAL_FOLD = 0
UMAP_SEED = 42
N_NEIGHBORS = 15
MIN_DIST = 0.1
MAX_POINTS = 2000
MAIN_FUSIONS: Tuple[str, ...] = (
    "concat", "concat_mlp", "affine_product_rms", "transformer_shared_cls",
)
SYNTH_REGIMES: Tuple[str, ...] = ("synergistic", "mixed")
# Class colours / markers in fixed order (reference categorical palette).
CLASS_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                "#6250d6", "#e34948")
CLASS_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def project(z: np.ndarray) -> np.ndarray:
    import umap

    reducer = umap.UMAP(
        n_neighbors=min(N_NEIGHBORS, max(2, len(z) - 1)), min_dist=MIN_DIST,
        random_state=UMAP_SEED, n_jobs=1,
    )
    return reducer.fit_transform(z)


def _scatter(ax, xy, labels, names: Sequence[str]) -> None:
    # Shuffled draw order so no class is systematically painted on top.
    order = np.random.default_rng(UMAP_SEED).permutation(len(labels))
    colors = np.array([CLASS_COLORS[int(v) % len(CLASS_COLORS)] for v in labels])
    for k in range(len(names)):
        idx = order[labels[order] == k]
        ax.scatter(xy[idx, 0], xy[idx, 1], c=colors[idx], marker=CLASS_MARKERS[k % 8],
                   s=9 if len(labels) > 500 else 18, linewidths=0, alpha=0.7,
                   label=names[k])


def _blank(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(MUTED)
        spine.set_linewidth(0.5)


def _missing(ax) -> None:
    ax.text(0.5, 0.5, "not run", ha="center", va="center", color=MUTED,
            fontsize=8, transform=ax.transAxes)


def _save(fig, dest: Path, name: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(dest / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _synth_latent(
    stage_out: Path, ds, regime: str, fusion: str, head: str, *, seed: int, n: int,
) -> Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """(UMAP coordinates, colourings) for one synthetic cell, or None."""
    cell = sw.Cell("main", regime, SYNTH_RHO, n, head, fusion)
    path = Path(latent_path(stage_out, arm=cell.arm, cohort="synth", fusion=fusion,
                            fold=0, seed=seed, model_seed=cell.model_seed))
    if not path.is_file():
        return None
    with np.load(path) as f:
        z, ids = f["z_test"], f["ids_test"]
    # Same world rows in every panel: dumps share the test order.
    keep = np.random.default_rng(UMAP_SEED).permutation(len(z))[:MAX_POINTS]
    pos = ds.y.index.get_indexer(ids[keep])
    colourings = {"label y": ds.y.to_numpy().astype(int)[pos]}
    if ds.synergy_factors is not None:
        a, b = ds.synergy_factors
        colourings["factor a (view 1)"] = np.asarray(a)[pos]
        colourings["factor b (view 2)"] = np.asarray(b)[pos]
    return project(z[keep]), colourings


def _factor_grid(
    columns: List[Tuple[str, Optional[tuple]]], title: str, dest: Path, name: str,
) -> bool:
    ran = [c for _, c in columns if c is not None]
    if not ran:
        return False
    rows = list(ran[0][1])
    fig, axes = plt.subplots(len(rows), len(columns), squeeze=False,
                             figsize=(2.6 * len(columns), 2.5 * len(rows)))
    for j, (col_title, cell) in enumerate(columns):
        axes[0][j].set_title(col_title, fontsize=9, color=INK)
        for i, row in enumerate(rows):
            ax = axes[i][j]
            _blank(ax)
            if cell is None:
                _missing(ax)
                continue
            _scatter(ax, cell[0], cell[1][row], ["0", "1", "2"])
    for i, row in enumerate(rows):
        axes[i][0].set_ylabel(row, fontsize=9, color=INK)
    handles, labels = next(
        ax.get_legend_handles_labels() for ax in axes.flat if ax.collections
    )
    fig.legend(handles, labels, title="class (of the row's variable)", loc="lower center",
               ncol=3, frameon=False, fontsize=8, title_fontsize=8, markerscale=1.5,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, dest, name)
    return True


def _operator_grid(
    panels: List[Tuple[str, Optional[Tuple[np.ndarray, np.ndarray]]]],
    names: Sequence[str], title: str, dest: Path, name: str,
) -> bool:
    if all(p is None for _, p in panels):
        return False
    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.5 * nrows),
                             squeeze=False)
    handles: dict = {}
    for ax, (panel_title, panel) in zip(axes.flat, panels):
        _blank(ax)
        ax.set_title(panel_title, fontsize=8, color=INK)
        if panel is None:
            _missing(ax)
            continue
        _scatter(ax, panel[0], panel[1], names)
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    ordered = [n for n in names if n in handles]
    fig.legend([handles[n] for n in ordered], ordered, loc="lower center",
               ncol=min(len(ordered), 5), frameon=False, fontsize=8, markerscale=1.3,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, dest, name)
    return True


def synth_figures(
    out_dir: Path, tier: str, dest: Path, *, seed: int = WORLD_SEED, n: int = SYNTH_N,
) -> Dict[str, bool]:
    stage_out = Path(out_dir) / "synth_worlds" / tier
    n_test, n_max = sw.world_sizes(tier == "smoke")
    made: Dict[str, bool] = {}
    if not (stage_out / "latents").is_dir():
        return made
    for regime in SYNTH_REGIMES:
        ds, _ = sw.make_world(regime=regime, rho=SYNTH_RHO, world_seed=seed, tier=tier,
                              n_total=n_test + n_max)
        linear = {f: _synth_latent(stage_out, ds, regime, f, "linear", seed=seed, n=n)
                  for f in PAPER1_FUSIONS}
        where = f"world {seed}, ρ = {SYNTH_RHO}, N = {n}, test latents"
        made[f"umap_synth_{regime}"] = _factor_grid(
            [(OPERATOR_STYLE[f]["label"], linear[f]) for f in MAIN_FUSIONS],
            f"{regime} · linear head · {where}", dest, f"umap_synth_{regime}",
        )
        made[f"umap_synth_all_{regime}"] = _operator_grid(
            [(OPERATOR_STYLE[f]["label"],
              None if c is None else (c[0], c[1]["label y"]))
             for f, c in linear.items()],
            ["0", "1", "2"], f"{regime} · linear head · colour = label · {where}",
            dest, f"umap_synth_all_{regime}",
        )
        if regime == "synergistic":
            made["umap_placement"] = _factor_grid(
                [("A: z after G (concat + MLP, linear head)", linear["concat_mlp"]),
                 ("B: z before G (concat, MLP head)",
                  _synth_latent(stage_out, ds, regime, "concat", "mlp", seed=seed, n=n))],
                f"matched placement pair · {regime} · {where}", dest, "umap_placement",
            )
    return made


def real_figures(
    out_dir: Path, tier: str, dest: Path, *, partition: int = REAL_PARTITION,
) -> Dict[str, bool]:
    stage_out = Path(out_dir) / "subtype" / tier
    made: Dict[str, bool] = {}
    for cohort in RANKED_COHORTS:
        panels = []
        names: List[str] = []
        for fusion in PAPER1_FUSIONS:
            path = Path(latent_path(
                stage_out, arm=primary_arm(), cohort=cohort, fusion=fusion,
                fold=REAL_FOLD, seed=partition,
            ))
            panel = None
            if path.is_file():
                with np.load(path) as f:
                    # Targets are integer codes; map them back to subtype names.
                    subtypes = resolve_molecular_subtype(cohort, subtype_source="pancan")[1]
                    names = [subtypes[int(float(c))] for c in f["class_names"]]
                    panel = (project(f["z_test"]), f["y_test"])
            panels.append((OPERATOR_STYLE[fusion]["label"], panel))
        made[f"umap_real_{cohort}"] = _operator_grid(
            panels, names,
            f"{cohort.upper()} molecular subtype · test patients of partition {partition}, "
            f"fold {REAL_FOLD} · linear head", dest, f"umap_real_{cohort}",
        )
    return made


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tier", default="full", choices=("smoke", "full"))
    p.add_argument("--dest", type=Path, default=None)
    p.add_argument("--world-seed", type=int, default=WORLD_SEED,
                   help="Development checks only; the paper uses the default.")
    p.add_argument("--n", type=int, default=SYNTH_N)
    p.add_argument("--partition", type=int, default=REAL_PARTITION)
    args = p.parse_args(argv)
    dest = args.dest or args.out_dir / "analysis" / args.tier / "figures"
    made = synth_figures(args.out_dir, args.tier, dest, seed=args.world_seed, n=args.n)
    made.update(real_figures(args.out_dir, args.tier, dest, partition=args.partition))
    print(made)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
