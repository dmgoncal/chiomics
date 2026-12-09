"""Chapter 8 figures from the E1-E4 output tables (static PDF + PNG).

Reads ``<out_root>/e{1,2,3,4}/`` and writes ``<out_root>/figures/``:

* ``fig_e1_predictability``: per-feature cross-validated R2 of each glyco
  representation from each context (permuted, RNA, protein, all omics, parent
  protein, all omics + parent), one panel per representation.
* ``fig_e2_forest``: E2 augmentation contrasts (mean delta, 95% CI) per
  endpoint, with the PCA context (E2) and the frozen-XVAE context (E4) side
  by side.
* ``fig_e3_volcano``: paired tumour-vs-normal volcano for gene-level glyco
  (G-raw) and glycoforms (G-site), hits coloured by surface tier.
* ``fig_e3_funnel``: tumour-up genes narrowed to surface candidates.
* ``fig_e4_transfer``: frozen pan-CPTAC latent vs PDAC's own PCs, as glyco
  context (per-feature R2) and as survival context (pooled C-index).

No numbers are computed here beyond medians and counts of the saved tables.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Reference categorical slots 1-3 (validated all-pairs) and neutral inks.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, FAINT = "#0b0b0b", "#52514e", "#8a8986", "#d4d3cf"

REPS = ["G-raw", "G-resid", "G-site", "G-trait-gene"]
REP_TITLES = {
    "G-raw": "Gene-level glyco (G-raw)",
    "G-resid": "Protein-residualized (G-resid)",
    "G-site": "Glycoform within site (G-site)",
    "G-trait-gene": "Glycan class per gene (G-trait-gene)",
}
E1_VARIANTS = [
    ("ctx_all_perm", "All omics, permuted"),
    ("ctx_rna", "RNA"),
    ("ctx_protein", "Protein"),
    ("ctx_all", "All omics (PCs)"),
    ("parent", "Parent gene only"),
    ("ctx_all_parent", "All omics + parent gene"),
]
ENDPOINTS = [("os", "Overall survival", "Δ C-index"),
             ("lvi_present", "Lymphovascular invasion", "Δ AUC"),
             ("pN_positive", "Nodal involvement (pN+)", "Δ AUC")]
E2_CONTRASTS = [
    ("C+Z − C", "C+Z − C"),
    ("C+Z+G-trait − C+Z", "C+Z+G-trait − C+Z"),
    ("Z+G-trait − Z", "Z+G-trait − Z (gate)"),
    ("Z+G-trait-gene − Z", "Z+G-trait-gene − Z"),
    ("Z+G-site − Z", "Z+G-site − Z"),
    ("Z+G-resid − Z", "Z+G-resid − Z"),
    ("Z+G-raw − Z", "Z+G-raw − Z"),
]
GATE_CONTRAST = "Z+G-trait − Z"
E4_VARIANTS = [("xvae_perm", "Latent PCs, permuted"),
               ("xvae_mlp", "Latent, MLP decoder"),
               ("xvae", "Latent PCs (primary)"),
               ("xvae_full", "Full latent (128)"),
               ("ctx_all", "PDAC's own PCs")]
SURFACE_TIERS = {"tier1": ("Surface, glyco-specific change", BLUE),
                 "tier2": ("Surface, follows protein", ORANGE)}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    return plt


def _save(fig, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=220, bbox_inches="tight")
        paths.append(p)
    _plt().close(fig)
    return paths


def _grid(ax, axis="x"):
    ax.grid(axis=axis, color=FAINT, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- E1


def plot_e1(out_root: Path, out_dir: Path) -> Optional[List[Path]]:
    per = out_root / "e1" / "per_feature.csv"
    if not per.exists():
        return None
    df = pd.read_csv(per)
    summ = json.loads((out_root / "e1" / "summary.json").read_text())["results"]
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.4), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, rep in zip(axes, REPS):
        sub = df[df["target"] == rep]
        data, labels = [], []
        for var, lab in E1_VARIANTS:
            v = sub.loc[sub["variant"] == var, "r2_mean"].dropna().to_numpy()
            data.append(v if len(v) else np.array([np.nan]))
            labels.append(lab)
        pos = np.arange(len(data))
        bp = ax.boxplot(data, positions=pos, vert=False, widths=0.55,
                        showfliers=False, patch_artist=True,
                        medianprops={"color": INK, "lw": 1.2},
                        whiskerprops={"color": MUTED, "lw": 0.8},
                        capprops={"color": MUTED, "lw": 0.8},
                        boxprops={"lw": 0})
        for i, box in enumerate(bp["boxes"]):
            var = E1_VARIANTS[i][0]
            box.set_facecolor(FAINT if var.endswith("perm") else
                              (BLUE if var == "ctx_all" else "#a9c8ee"))
        null95 = summ.get(rep, {}).get("null95")
        if null95 is not None:
            ax.axvline(null95, color=MUTED, ls=":", lw=0.9)
        ax.axvline(0, color=MUTED, lw=0.6)
        med = sub[sub["variant"] == "ctx_all"]["r2_mean"].median()
        # features that could be scored (r2 defined), as in the E1 report
        n = int(sub.loc[sub["variant"] == "ctx_all", "r2_mean"].notna().sum())
        ax.set_title(f"{REP_TITLES[rep]}\n{n} features, median {med:.2f}",
                     loc="left", color=INK)
        ax.set_yticks(pos)
        ax.set_yticklabels(labels)
        if ax in axes[2:]:
            ax.set_xlabel("Cross-validated R² per feature")
        ax.set_xlim(-0.25, 1.0)
        _grid(ax)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    return _save(fig, out_dir, "fig_e1_predictability")


# ---------------------------------------------------------------- E2 / E4


def _contrasts(path: Path) -> Optional[pd.DataFrame]:
    return pd.read_csv(path) if path.exists() else None


def plot_e2_forest(out_root: Path, out_dir: Path) -> Optional[List[Path]]:
    pca = _contrasts(out_root / "e2" / "contrasts.csv")
    if pca is None:
        return None
    xvae = _contrasts(out_root / "e4" / "e2_xvae" / "contrasts.csv")
    series = [("PDAC's own PCs (E2)", pca, BLUE, -0.17, "o")]
    if xvae is not None:
        series.append(("Frozen pan-CPTAC latent (E4)", xvae, ORANGE, 0.17, "s"))
    else:
        series[0] = (series[0][0], pca, BLUE, 0.0, "o")
    plt = _plt()
    fig, axes = plt.subplots(1, len(ENDPOINTS), figsize=(6.3, 3.3), sharey=True)
    y = np.arange(len(E2_CONTRASTS))
    for ax, (ep, title, xlab) in zip(axes, ENDPOINTS):
        ax.axvline(0, color=MUTED, lw=0.8)
        for name, tab, col, off, mk in series:
            t = tab[tab["endpoint"] == ep].set_index("contrast")
            rows = [c for c, _ in E2_CONTRASTS]
            sel = t.reindex(rows)
            ok = sel["mean_delta"].notna().to_numpy()
            yy = y[ok] + off
            ax.hlines(yy, sel["ci_lo"][ok], sel["ci_hi"][ok], color=col, lw=1.6,
                      zorder=2)
            ax.plot(sel["mean_delta"][ok], yy, mk, ms=5, color=col, mec="white",
                    mew=0.8, label=name, zorder=3)
        gate_y = [c for c, _ in E2_CONTRASTS].index(GATE_CONTRAST)
        ax.axhspan(gate_y - 0.45, gate_y + 0.45, color="#f1f0ec", zorder=0)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel(xlab)
        _grid(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in E2_CONTRASTS])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(series),
               bbox_to_anchor=(0.6, 1.07))
    fig.tight_layout(w_pad=0.8)
    return _save(fig, out_dir, "fig_e2_forest")


def plot_e4_transfer(out_root: Path, out_dir: Path) -> Optional[List[Path]]:
    rec = out_root / "e4" / "recon_per_feature.csv"
    if not rec.exists():
        return None
    df = pd.read_csv(rec)
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.7),
                             gridspec_kw={"width_ratios": [1, 1.15, 1]})

    # A: per-feature scatter, G-raw
    ax = axes[0]
    wide = (df[df["target"] == "G-raw"]
            .pivot_table(index="feature", columns="variant", values="r2_mean"))
    wide = wide.dropna(subset=["ctx_all", "xvae"])
    ax.plot([-0.3, 1], [-0.3, 1], color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.scatter(wide["ctx_all"], wide["xvae"], s=9, color=ORANGE, alpha=0.55,
               lw=0, zorder=2)
    better = float((wide["xvae"] > wide["ctx_all"]).mean())
    ax.set_xlim(-0.3, 1)
    ax.set_ylim(-0.3, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("R², PDAC's own PCs")
    ax.set_ylabel("R², frozen latent")
    ax.set_title(f"A  G-raw ({len(wide)} genes):\nlatent better for "
                 f"{better:.0%}", loc="left", color=INK)
    _grid(ax, "both")

    # B: median R2 per variant per target
    ax = axes[1]
    targets = [t for t in REPS if t in set(df["target"])]
    y = np.arange(len(targets))
    offs = np.linspace(-0.3, 0.3, len(E4_VARIANTS))
    marks = {"ctx_all": (BLUE, "o"), "xvae": (ORANGE, "s"),
             "xvae_full": (ORANGE, "D"), "xvae_mlp": (ORANGE, "^"),
             "xvae_perm": (MUTED, "x")}
    for (var, lab), off in zip(E4_VARIANTS, offs):
        med = [df[(df["target"] == t) & (df["variant"] == var)]["r2_mean"].median()
               for t in targets]
        col, mk = marks[var]
        ax.plot(med, y + off, mk, color=col, ms=4,
                mfc=col if mk != "D" else "white", mec=col, label=lab, lw=0)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(targets)
    ax.invert_yaxis()
    ax.set_xlabel("Median R² per feature")
    ax.set_title("B  Glyco prediction\nby context", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2,
              fontsize=5.5, handletextpad=0.2, columnspacing=0.8)
    _grid(ax)

    # C: pooled OS C-index per arm, two contexts
    ax = axes[2]
    arms = [("C", "Clinical"), ("Z", "Context"), ("C+Z", "Clin. + context"),
            ("Z+G-raw", "Context + G-raw"), ("G-raw", "G-raw alone")]
    srcs = [("PDAC's own PCs", out_root / "e2" / "pooled_metrics.csv", BLUE,
             -0.15, "o"),
            ("Frozen latent", out_root / "e4" / "e2_xvae" / "pooled_metrics.csv",
             ORANGE, 0.15, "s")]
    yy = np.arange(len(arms))
    for name, path, col, off, mk in srcs:
        if not path.exists():
            continue
        pm = pd.read_csv(path)
        pm = pm[pm["endpoint"] == "os"].groupby("arm")["pooled"]
        mean, lo, hi = pm.mean(), pm.min(), pm.max()
        a = [k for k, _ in arms]
        ok = mean.reindex(a).notna().to_numpy()
        ax.hlines(yy[ok] + off, lo.reindex(a)[ok], hi.reindex(a)[ok], color=col,
                  lw=1.4)
        ax.plot(mean.reindex(a)[ok], yy[ok] + off, mk, color=col, ms=5,
                mec="white", mew=0.8, label=name)
    ax.axvline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_yticks(yy)
    ax.set_yticklabels([lab for _, lab in arms])
    ax.invert_yaxis()
    ax.set_xlabel("Pooled OS C-index")
    ax.set_title("C  Survival\n(range over 5 repeats)", loc="left", color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=1,
              fontsize=5.5, handletextpad=0.3)
    _grid(ax)
    fig.tight_layout(w_pad=0.8)
    return _save(fig, out_dir, "fig_e4_transfer")


# ---------------------------------------------------------------- E3


def _label_points(ax, pts: Dict[str, tuple]) -> None:
    """Direct labels, nudged apart vertically so neighbours do not collide."""
    placed: List[tuple] = []
    y0, y1 = ax.get_ylim()
    step = (y1 - y0) * 0.05
    for name, (x, y) in sorted(pts.items(), key=lambda kv: -kv[1][1]):
        ty = y
        while any(abs(ty - py) < step and abs(x - px) < 0.6 for px, py in placed):
            ty -= step
        placed.append((x, ty))
        ax.annotate(name, (x, y), xytext=(x + 0.15, ty), fontsize=5.5,
                    color=INK, va="center",
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.5})


def _e3_hit_mask(paired: pd.DataFrame, cfg: Dict) -> pd.Series:
    return ((paired["q"] < cfg["max_fdr"])
            & (paired["median_delta"] >= cfg["min_median_log2fc"])
            & (paired["frac_up"] >= cfg["min_frac_tumor_up"]))


def plot_e3_volcano(out_root: Path, out_dir: Path) -> Optional[List[Path]]:
    e3 = out_root / "e3"
    if not (e3 / "paired_G-raw.csv").exists():
        return None
    cfg = json.loads((e3 / "summary.json").read_text())["config"]
    genes = pd.read_csv(e3 / "candidate_genes.csv").set_index("gene")
    hits = pd.read_csv(e3 / "hits.csv")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2))
    for ax, rep, title in zip(axes, ["G-raw", "G-site"],
                              ["A  Gene-level glyco (G-raw)",
                               "B  Glycoform within site (G-site)"]):
        p = pd.read_csv(e3 / f"paired_{rep}.csv", index_col=0)
        p = p.dropna(subset=["q", "median_delta"])
        ylog = -np.log10(p["q"].clip(lower=1e-300))
        hit = _e3_hit_mask(p, cfg)
        gene_of = (hits[hits["representation"] == rep]
                   .set_index("feature")["gene"].to_dict())
        tier = pd.Series("none", index=p.index)
        for f in p.index[hit]:
            g = gene_of.get(f, f if rep == "G-raw" else None)
            t = genes["tier"].get(g, "") if g is not None else ""
            tier[f] = t if t in SURFACE_TIERS else "hit"
        ax.scatter(p["median_delta"][tier == "none"], ylog[tier == "none"], s=5,
                   color=FAINT, lw=0, zorder=1, label="Not a tumor-up hit")
        ax.scatter(p["median_delta"][tier == "hit"], ylog[tier == "hit"], s=9,
                   color=MUTED, lw=0, zorder=2, label="Hit, not on the surface")
        for t, (lab, col) in SURFACE_TIERS.items():
            m = tier == t
            ax.scatter(p["median_delta"][m], ylog[m], s=14, color=col,
                       edgecolor="white", lw=0.4, zorder=3, label=lab)
        ax.axvline(cfg["min_median_log2fc"], color=MUTED, ls=":", lw=0.8)
        ax.axhline(-np.log10(cfg["max_fdr"]), color=MUTED, ls=":", lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.6)
        if rep == "G-raw":
            # positive controls: ringed and labelled
            ctl = [g for g in cfg["positive_controls"]["genes"] if g in p.index]
            ax.scatter(p.loc[ctl, "median_delta"], ylog[ctl], s=40,
                       facecolor="none", edgecolor=INK, lw=0.7, zorder=4,
                       label="Positive control")
            lab = {g: (p.at[g, "median_delta"], ylog[g]) for g in ctl}
        else:
            # strongest tier-1 glycoform per gene, top six genes
            t1 = list(p.index[tier == "tier1"])
            best = (pd.DataFrame({"f": t1, "g": [gene_of[f] for f in t1],
                                  "q": p.loc[t1, "q"].to_numpy()})
                    .sort_values("q").drop_duplicates("g").head(6))
            lab = {r.g: (p.at[r.f, "median_delta"], ylog[r.f])
                   for r in best.itertuples()}
        _label_points(ax, lab)
        n_hit = int(hit.sum())
        ax.set_title(f"{title}\n{n_hit} of {len(p):,} tumor-up",
                     loc="left", color=INK)
        ax.set_xlabel("Median paired log2 FC, tumor vs normal")
        ax.set_ylabel("−log10 q (BH)")
        _grid(ax, "both")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, markerscale=1.3,
               bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(w_pad=2)
    return _save(fig, out_dir, "fig_e3_volcano")


def e3_funnel_counts(genes: pd.DataFrame) -> List[tuple]:
    """Gene counts along the candidate filter, in order."""
    surface = genes["location"].isin(["surface", "surface+secreted"])
    stroma = genes["tier"].astype(str).str.startswith("stroma")
    return [
        ("Tumor-up glycoprotein genes", len(genes)),
        ("Replicated in unpaired tumors", int((genes["replicated_frac"] > 0).sum())),
        ("Annotated cell surface (UniProt)", int(surface.sum())),
        ("Not stroma-tracking", int((surface & ~stroma).sum())),
        ("Glyco-specific change (tier 1)", int((genes["tier"] == "tier1").sum())),
    ]


def plot_e3_funnel(out_root: Path, out_dir: Path) -> Optional[List[Path]]:
    path = out_root / "e3" / "candidate_genes.csv"
    if not path.exists():
        return None
    genes = pd.read_csv(path)
    steps = e3_funnel_counts(genes)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.4, 1.9))
    y = np.arange(len(steps))
    vals = [v for _, v in steps]
    cols = [FAINT] * (len(steps) - 1) + [BLUE]
    cols[2] = cols[3] = "#a9c8ee"
    ax.barh(y, vals, height=0.62, color=cols, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.01, yi, str(v), va="center", fontsize=6.5,
                color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([s for s, _ in steps])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set_xlabel("Genes")
    tier2 = int((genes["tier"] == "tier2").sum())
    ax.set_title(f"Plus {tier2} tier-2 genes whose glyco follows protein",
                 loc="left", color=INK2, fontsize=6.5)
    _grid(ax)
    fig.tight_layout()
    return _save(fig, out_dir, "fig_e3_funnel")


# ---------------------------------------------------------------- driver


def run(out_root: Path, out_dir: Optional[Path] = None) -> Dict[str, List[str]]:
    out_root = Path(out_root)
    out_dir = Path(out_dir) if out_dir else out_root / "figures"
    made: Dict[str, List[str]] = {}
    for name, fn in [("e1", plot_e1), ("e2", plot_e2_forest),
                     ("e3_volcano", plot_e3_volcano), ("e3_funnel", plot_e3_funnel),
                     ("e4", plot_e4_transfer)]:
        paths = fn(out_root, out_dir)
        if paths is None:
            logger.warning("skipping %s: inputs missing", name)
            continue
        made[name] = [str(p) for p in paths]
    return made
