"""Main figures from the analysis tables.

  python -m experiments.benchmark.figures --analysis <OUT>/analysis/full

Writes ``fig_e1``, ``fig_e2``, ``fig_e3`` and ``fig_real`` as PDF + PNG next to
the tables (or ``--dest``). Each figure reads only its CSV, so it can be
regenerated after any table changes. When ``tier2_levels.csv`` and ``real_levels.csv``
exist, ``fig_real`` gains a second row of absolute R-main macro-F1 with the
Tier-2 min-max range as a shaded reference band (never ranked). Operator
colours are fixed per operator (reference categorical order, never cycled) and every mark is also labelled or
in a legend with a distinct marker, so identity never rests on colour alone.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DELTA = 0.02
# Fixed operator -> colour / marker (reference palette slots 1-8, light mode).
OPERATOR_STYLE: Dict[str, Dict[str, str]] = {
    "avg": {"color": "#2a78d6", "marker": "o", "label": "mean pooling"},
    "concat_mlp": {"color": "#eb6834", "marker": "s", "label": "concat + MLP (G)"},
    "affine_product_rms": {"color": "#1baf7a", "marker": "D", "label": "affine product (RMS)"},
    "lowrank_bilinear": {"color": "#eda100", "marker": "^", "label": "low-rank bilinear"},
    "modality_mlp_softattn": {"color": "#e87ba4", "marker": "v", "label": "soft attention (modality MLP)"},
    "self_attn": {"color": "#008300", "marker": "P", "label": "self-attention"},
    "transformer_shared_cls": {"color": "#6250d6", "marker": "X", "label": "transformer (CLS)"},
    "concat": {"color": "#e34948", "marker": "*", "label": "concat (reference)"},
}
INK = "#2b2b2b"
MUTED = "#8a8a85"
GRID = "#e6e5e0"
REGIME_STYLE = {
    "synergistic": {"linestyle": "-", "marker": "o", "offset": 0.97},
    "mixed": {"linestyle": "--", "marker": "s", "offset": 1.03},
    "redundant": {"linestyle": ":", "marker": "^", "offset": 1.0},
    "unique": {"linestyle": "-.", "marker": "D", "offset": 1.0},
}


def _style(ax) -> None:
    ax.grid(axis="both", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def _log_n_axis(ax, ns) -> None:
    """Log-scaled N axis with only the design points labelled."""
    ax.set_xscale("log")
    ax.set_xticks(sorted(ns))
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def _read(analysis: Path, name: str) -> Optional[pd.DataFrame]:
    path = analysis / f"{name}.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    return None if frame.empty else frame


def _label(f: str) -> str:
    return OPERATOR_STYLE.get(f, {}).get("label", f)


def _forest(ax, frame: pd.DataFrame, *, order: Sequence[str], band: bool) -> None:
    """Horizontal point + 95% CI per operator; optional ±δ band."""
    present = [f for f in order if f in set(frame["fusion"])]
    ys = np.arange(len(present))[::-1]
    if band:
        ax.axvspan(-DELTA, DELTA, color=GRID, alpha=0.7, linewidth=0)
    ax.axvline(0.0, color=MUTED, linewidth=0.8)
    for y, f in zip(ys, present):
        r = frame[frame["fusion"] == f].iloc[0]
        st = OPERATOR_STYLE.get(f, {"color": INK, "marker": "o"})
        ax.plot([r["ci95_lo"], r["ci95_hi"]], [y, y], color=st["color"], linewidth=2,
                solid_capstyle="round")
        ax.plot([r["mean"]], [y], marker=st["marker"], color=st["color"], markersize=7,
                markeredgecolor="white", markeredgewidth=1.0, linestyle="none")
    ax.set_yticks(ys)
    ax.set_yticklabels([_label(f) for f in present], fontsize=8, color=INK)
    _style(ax)


def _save(fig, dest: Path, name: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(dest / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_e1(analysis: Path, dest: Path) -> bool:
    e1, cells = _read(analysis, "E1"), _read(analysis, "E1_cells")
    if e1 is None:
        return False
    order = [f for f in OPERATOR_STYLE if f != "concat"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
    _forest(axes[0], e1, order=order, band=False)
    axes[0].set_xlabel("I = Δ(linear head) − Δ(MLP head), macro-F1", fontsize=8)
    axes[0].set_title("E1 · fusion × head interaction (synergistic)", fontsize=9,
                      loc="left", color=INK)
    if cells is not None:
        sub = cells[(cells["regime"] == "synergistic") & (cells["rho"] == 0.5)]
        ax = axes[1]
        ax.axhline(0.0, color=MUTED, linewidth=0.8)
        for f in order:
            g = sub[sub["fusion"] == f].sort_values("n")
            if g.empty:
                continue
            st = OPERATOR_STYLE[f]
            ax.plot(g["n"], g["mean_delta_linear"], color=st["color"], marker=st["marker"],
                    linewidth=2, markersize=6, label=_label(f))
            ax.plot(g["n"], g["mean_delta_mlp"], color=st["color"], marker=st["marker"],
                    linewidth=1.2, linestyle="--", markersize=5, alpha=0.8)
        _log_n_axis(ax, sub["n"].unique())
        ax.set_xlabel("labelled budget N", fontsize=8)
        ax.set_ylabel("operator − concat, macro-F1", fontsize=8)
        ax.set_title("solid: linear head · dashed: MLP head (ρ = 0.5)", fontsize=9,
                     loc="left", color=INK)
        _style(ax)
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _save(fig, dest, "fig_e1")
    return True


def fig_e2(analysis: Path, dest: Path) -> bool:
    e2 = _read(analysis, "E2")
    if e2 is None:
        return False
    ns = sorted(e2["n"].unique())
    order = ["lowrank_bilinear", "affine_product_rms", "modality_mlp_softattn",
             "self_attn", "transformer_shared_cls"]
    fig, axes = plt.subplots(1, len(ns), figsize=(3.4 * len(ns), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, ns):
        _forest(ax, e2[e2["n"] == n], order=order, band=True)
        ax.set_title(f"N = {n}", fontsize=9, loc="left", color=INK)
        ax.set_xlabel("operator − concat + MLP (G), macro-F1", fontsize=8)
    fig.suptitle("E2 · specialised vs generic joint nonlinearity (linear head, synergistic, ρ = 0.5;"
                 " band ±0.02)", fontsize=9, x=0.01, ha="left", color=INK, y=1.06)
    _save(fig, dest, "fig_e2")
    return True


def fig_e3(analysis: Path, dest: Path) -> bool:
    e3 = _read(analysis, "E3")
    if e3 is None:
        return False
    metrics = [("macro_f1", "head macro-F1"), ("log_loss", "head log-loss (lower = better)"),
               ("test_probe_main_f1", "linear probe on z"), ("test_probe_mlp_f1", "MLP probe on z")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    fig.subplots_adjust(wspace=0.35)
    for ax, (metric, title) in zip(axes, metrics):
        sub = e3[e3["metric"] == metric]
        ax.axhline(0.0, color=MUTED, linewidth=0.8)
        if metric == "macro_f1":
            ax.axhspan(-DELTA, DELTA, color=GRID, alpha=0.7, linewidth=0)
        for regime, g in sub.groupby("regime"):
            g = g.sort_values("n")
            st = REGIME_STYLE.get(regime, {"linestyle": "-", "marker": "o", "offset": 1.0})
            ax.errorbar(g["n"] * st["offset"], g["mean"],
                        yerr=[g["mean"] - g["ci95_lo"], g["ci95_hi"] - g["mean"]],
                        color=INK, linestyle=st["linestyle"], marker=st["marker"],
                        markersize=5, linewidth=1.5, capsize=2, label=regime)
        if not sub.empty:
            _log_n_axis(ax, sub["n"].unique())
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_xlabel("labelled budget N", fontsize=8)
        _style(ax)
    axes[0].set_ylabel("A − B", fontsize=8)
    axes[-1].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("E3 · matched placement: A = concat + G + linear head (z after G) vs "
                 "B = concat + G∘C head (z before G), ρ = 0.5", fontsize=9, x=0.01, ha="left",
                 color=INK, y=1.06)
    _save(fig, dest, "fig_e3")
    return True


def fig_real(analysis: Path, dest: Path) -> bool:
    e5 = _read(analysis, "E5_main")
    if e5 is None:
        return False
    cohorts = [c for c in ("brca", "ucec", "stad", "sarc", "pooled") if c in set(e5["cohort"])]
    order = [f for f in OPERATOR_STYLE if f != "concat"]
    tier2, levels = _read(analysis, "tier2_levels"), _read(analysis, "real_levels")
    if tier2 is not None and levels is not None:
        return _fig_real_with_tier2(e5, levels, tier2, cohorts, order, dest)
    fig, axes = plt.subplots(1, len(cohorts), figsize=(2.6 * len(cohorts), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cohorts):
        _forest(ax, e5[e5["cohort"] == c], order=order, band=True)
        ax.set_title(c.upper() if c != "pooled" else "pooled (4 cohorts)", fontsize=9,
                     loc="left", color=INK)
        ax.set_xlabel("operator − concat", fontsize=8)
    fig.suptitle("Real subtype (R-main, linear head): corrected 95% CI, band ±0.02 macro-F1",
                 fontsize=9, x=0.01, ha="left", color=INK, y=1.06)
    _save(fig, dest, "fig_real")
    return True


def fig_real_context(analysis: Path, dest: Path) -> bool:
    """Absolute R-main macro-F1 per operator, against the Tier-2 range.

    The grey band spans the lowest to highest Tier-2 reference mean in each
    cohort; the dashed line marks the best one. References are context and are
    never ranked.
    """
    absolute, tier2 = _read(analysis, "real_absolute"), _read(analysis, "tier2")
    if absolute is None:
        return False
    sub = absolute[absolute["set"] == "R-main linear"]
    cohorts = [c for c in ("brca", "ucec", "stad", "sarc") if c in set(sub["cohort"])]
    if not cohorts:
        return False
    order = list(OPERATOR_STYLE)
    fig, axes = plt.subplots(1, len(cohorts), figsize=(2.6 * len(cohorts), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cohorts):
        g = sub[sub["cohort"] == c].set_index("fusion")
        present = [f for f in order if f in g.index]
        ys = np.arange(len(present))[::-1]
        if tier2 is not None:
            t = tier2[tier2["cohort"] == c]
            if not t.empty:
                ax.axvspan(t["mean"].min(), t["mean"].max(), color=GRID, alpha=0.8,
                           linewidth=0)
                best = t.loc[t["mean"].idxmax()]
                ax.axvline(best["mean"], color=MUTED, linewidth=1, linestyle="--")
                ax.text(best["mean"], ys.max() + 0.6, f"best Tier-2: {best['arm']}",
                        fontsize=6, color=MUTED, ha="right", va="bottom")
        for y, f in zip(ys, present):
            st = OPERATOR_STYLE[f]
            ax.plot([g.loc[f, "mean"]], [y], marker=st["marker"], color=st["color"],
                    markersize=10 if st["marker"] == "*" else 7, markeredgecolor="white",
                    markeredgewidth=1.0, linestyle="none")
        ax.set_yticks(ys)
        ax.set_yticklabels([_label(f) for f in present], fontsize=8, color=INK)
        ax.set_title(c.upper(), fontsize=9, loc="left", color=INK)
        ax.set_xlabel("test macro-F1 (mean of 25)", fontsize=8)
        _style(ax)
    fig.suptitle("Real subtype (R-main, linear head) against the Tier-2 range (band: lowest to "
                 "highest reference; dashed: best)", fontsize=9, x=0.01, ha="left", color=INK,
                 y=1.06)
    _save(fig, dest, "fig_real_context")
    return True


def fig_floors(analysis: Path, dest: Path) -> bool:
    """R-mech floors: full − best single assay; excluded − best remaining single."""
    floors = _read(analysis, "floors")
    if floors is None:
        return False
    comparisons = [("full_vs_best_single", "six assays − best single"),
                   ("excl_vs_best_remaining_single", "excluded − best remaining")]
    cohorts = [c for c in ("brca", "ucec", "stad", "sarc") if c in set(floors["cohort"])]
    order = list(OPERATOR_STYLE)
    fig, axes = plt.subplots(len(comparisons), len(cohorts),
                             figsize=(3.0 * len(cohorts), 3.0 * len(comparisons)),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(hspace=0.55, wspace=0.12)
    for row, (comp, title) in enumerate(comparisons):
        for col, c in enumerate(cohorts):
            ax = axes[row, col]
            sub = floors[(floors["comparison"] == comp) & (floors["cohort"] == c)]
            if sub.empty:
                ax.axis("off")
                ax.text(0.5, 0.5, "not applicable", transform=ax.transAxes, ha="center",
                        fontsize=8, color=MUTED)
                continue
            _forest(ax, sub, order=order, band=False)
            ax.set_title(f"{c.upper()}: {title}", fontsize=8, loc="left", color=INK)
            ax.set_xlabel("macro-F1 difference", fontsize=8)
    fig.suptitle("R-mech floors (complete cases; best single assay chosen on validation "
                 "per partition × fold; corrected 95% CI)", fontsize=9, x=0.01, ha="left",
                 color=INK, y=1.03)
    _save(fig, dest, "fig_floors")
    return True


def tier2_band(tier2: pd.DataFrame, cohort: str) -> Optional[tuple]:
    """(min, max) of the Tier-2 method means for one cohort (true methods only)."""
    sub = tier2[(tier2["metric"] == "macro_f1") & (tier2["cohort"] == cohort)
                & ~tier2["is_proxy"].astype(bool)]["mean"].dropna()
    return (float(sub.min()), float(sub.max())) if len(sub) else None


def _fig_real_with_tier2(e5, levels, tier2, cohorts, order, dest: Path) -> bool:
    """Top: E5 R-main deltas (as without Tier-2). Bottom: absolute R-main
    macro-F1 per operator with the Tier-2 range as a shaded reference band.

    Tier-2 methods are never ranked: the band shows only their
    min-max range, with no per-method marks.
    """
    lv = levels[(levels["stage"] == "subtype") & (levels["arm"] == "all_patients")
                & (levels["metric"] == "macro_f1")]
    full_order = order + ["concat"]
    fig, axes = plt.subplots(2, len(cohorts), figsize=(2.6 * len(cohorts), 6.2),
                             sharey="row", squeeze=False)
    fig.subplots_adjust(hspace=0.45)
    for j, c in enumerate(cohorts):
        ax = axes[0, j]
        _forest(ax, e5[e5["cohort"] == c], order=order, band=True)
        ax.set_title(c.upper() if c != "pooled" else "pooled (4 cohorts)", fontsize=9,
                     loc="left", color=INK)
        ax.set_xlabel("operator − concat", fontsize=8)
        ax = axes[1, j]
        sub = lv[lv["cohort"] == c]
        present = [f for f in full_order if f in set(sub["fusion"])]
        ys = np.arange(len(present))[::-1]
        band = tier2_band(tier2, c)
        if band is not None:
            ax.axvspan(band[0], band[1], color=GRID, alpha=0.9, linewidth=0)
            ax.text((band[0] + band[1]) / 2, 1.01, "Tier-2 range", fontsize=7, color=MUTED,
                    ha="center", va="bottom", transform=ax.get_xaxis_transform())
        for y, f in zip(ys, present):
            r = sub[sub["fusion"] == f].iloc[0]
            st = OPERATOR_STYLE.get(f, {"color": INK, "marker": "o"})
            if np.isfinite(r["ci95_lo"]):
                ax.plot([r["ci95_lo"], r["ci95_hi"]], [y, y], color=st["color"],
                        linewidth=2, solid_capstyle="round")
            ax.plot([r["mean"]], [y], marker=st["marker"], color=st["color"], markersize=7,
                    markeredgecolor="white", markeredgewidth=1.0, linestyle="none")
        ax.set_yticks(ys)
        ax.set_yticklabels([_label(f) for f in present], fontsize=8, color=INK)
        ax.set_xlabel("test macro-F1", fontsize=8)
        _style(ax)
    fig.suptitle("Real subtype (R-main, linear head). Top: operator − concat, corrected 95% CI,"
                 " band ±0.02. Bottom: macro-F1 level; shaded = Tier-2 references"
                 " (min–max, not ranked)", fontsize=9, x=0.01, ha="left", color=INK, y=0.98)
    _save(fig, dest, "fig_real")
    return True


def run(analysis: Path, dest: Optional[Path] = None) -> Dict[str, bool]:
    dest = dest or analysis / "figures"
    return {name: fn(analysis, dest) for name, fn in (
        ("fig_e1", fig_e1), ("fig_e2", fig_e2), ("fig_e3", fig_e3), ("fig_real", fig_real),
        ("fig_real_context", fig_real_context), ("fig_floors", fig_floors))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--dest", type=Path, default=None)
    args = p.parse_args(argv)
    print(run(args.analysis, args.dest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
