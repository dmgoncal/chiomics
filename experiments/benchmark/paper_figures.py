"""Figures as they appear in the paper.

  python -m experiments.benchmark.paper_figures --analysis <OUT>/analysis/full --dest <DIR>

The figures of ``figures.py`` without figure titles and panel prefixes, plus
``fig_factors`` (factor decoding, from ``factor_summary.csv``).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional, Sequence


import matplotlib.pyplot as plt
import numpy as np

from experiments.benchmark import figures as base

_PREFIX = re.compile(r"^E\d\s*·\s*")
_original_save = base._save


def _paper_save(fig, dest: Path, name: str) -> None:
    if fig._suptitle is not None:
        fig._suptitle.set_visible(False)
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            title = ax.get_title(loc=loc)
            if title:
                ax.set_title(_PREFIX.sub("", title), loc=loc, fontsize=9, color=base.INK)
    _original_save(fig, dest, name)


FACTOR_MARKS = (
    ("factor_a", "linear", "factor A, linear probe", "#2a78d6", "o", True),
    ("factor_b", "linear", "factor B, linear probe", "#1baf7a", "s", True),
    ("label", "linear", "label, linear probe", "#e34948", "^", False),
    ("label", "mlp", "label, MLP probe", "#6250d6", "D", False),
)


def fig_factors(analysis: Path, dest: Path, *, head: str = "linear", rho: float = 0.5) -> bool:
    """Factor and label decoding from z, synergistic regime, one panel per N."""
    frame = base._read(analysis, "factor_summary")
    if frame is None:
        return False
    sub = frame[(frame["block"] == "main") & (frame["regime"] == "synergistic")
                & (frame["rho"] == rho) & (frame["head"] == head)]
    if sub.empty:
        return False
    order = list(base.OPERATOR_STYLE)  # concat last, as in the other figures
    ns = sorted(sub["n"].unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(3.3 * len(ns), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    ys = np.arange(len(order))[::-1]
    offsets = np.linspace(0.27, -0.27, len(FACTOR_MARKS))
    for ax, n in zip(axes, ns):
        cell = sub[sub["n"] == n]
        ax.axvline(1 / 3, color=base.MUTED, linewidth=0.8, linestyle=":")
        ax.axvline(7 / 9, color=base.MUTED, linewidth=0.8, linestyle="--")
        for k, (factor, probe, label, color, marker, hollow) in enumerate(FACTOR_MARKS):
            for y, f in zip(ys, order):
                r = cell[(cell["fusion"] == f) & (cell["factor"] == factor)
                         & (cell["probe"] == probe)]
                if r.empty:
                    continue
                r = r.iloc[0]
                yy = y + offsets[k]
                ax.plot([r["ci95_lo"], r["ci95_hi"]], [yy, yy], color=color, linewidth=1.2)
                ax.plot([r["mean"]], [yy], marker=marker, markersize=5, linestyle="none",
                        color=color, markerfacecolor="white" if hollow else color,
                        markeredgecolor=color, label=label if y == ys[0] else None)
        ax.set_yticks(ys)
        ax.set_yticklabels([base._label(f) for f in order], fontsize=8, color=base.INK)
        ax.set_xlim(0.25, 1.0)
        ax.set_xlabel("test macro-F1 of the probe", fontsize=8)
        ax.set_title(f"N = {n:,}", fontsize=9, loc="left", color=base.INK)
        base._style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    base._save(fig, dest, "fig_factors")
    return True


def umaps(out_dir: Path, dest: Path, tier: str = "full") -> dict:
    """Re-render the prespecified UMAP cells without figure titles."""
    from experiments.benchmark import umaps as um

    saved = um._save

    def save(fig, d, name):
        if fig._suptitle is not None:
            fig._suptitle.set_visible(False)
        saved(fig, d, name)

    um._save = save
    try:
        made = um.synth_figures(out_dir, tier, dest)
        made.update(um.real_figures(out_dir, tier, dest))
    finally:
        um._save = saved
    return made


def run(analysis: Path, dest: Path) -> dict:
    base._save = _paper_save
    try:
        made = {
            "fig_e1": base.fig_e1(analysis, dest),
            "fig_e2": base.fig_e2(analysis, dest),
            "fig_e3": base.fig_e3(analysis, dest),
            "fig_real": base.fig_real(analysis, dest),
            "fig_floors": base.fig_floors(analysis, dest),
            "fig_factors": fig_factors(analysis, dest),
        }
    finally:
        base._save = _original_save
    return made


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--umap-out-dir", type=Path, default=None,
                   help="Output tree; when given, also render the UMAP figures.")
    args = p.parse_args(argv)
    print(run(args.analysis, args.dest))
    if args.umap_out_dir is not None:
        print(umaps(args.umap_out_dir, args.dest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
