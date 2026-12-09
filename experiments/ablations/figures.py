"""Ablation figures from the ``analysis/`` tables (written to ``<stage_out>/figures``).

* ``fig_ladder``: probe macro-F1 along the development ladder, with non-neural
  references.
* ``fig_unimodal``: per-assay deterministic vs variational AE (L0 vs L1).
* ``fig_effects``: forest plot of mechanism effects (knock-outs, knock-ins,
  collapse branch, architecture), coloured by verdict, with the +/- margin band.
* ``fig_collapse_curves``: validation KL / reconstruction per epoch for the L2
  collapse branch (C0 summed KL, C1-C3 remedies, L2 per-feature KL).
* ``fig_architecture``: probe macro-F1 vs parameter count for the width rule.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from experiments.ablations import protocol as S

logger = logging.getLogger(__name__)

PRIMARY = "probe_macro_f1"
LADDER = ["L0_best", "L1_best", "L2", "L3", "L4", "L5"]
LADDER_LABELS = {
    "L0_best": "AE\n(best assay)", "L1_best": "VAE\n(best assay)", "L2": "Joint VAE\n(concat)",
    "L3": "+ head", "L4": "+ cls. warm-up", "L5": "+ denoising\n(base)",
}
ASSAY_LABELS = {"rnaseq": "RNA-seq", "scnv": "Copy number", "methylation": "Methylation",
                "mutation": "Mutation", "mirna": "miRNA", "rppa": "RPPA"}
#: Readable row labels for the effects forest plot and the collapse legend.
EFFECT_LABELS = {
    "L2": "L2 per-feature KL", "C1": "C1 KL warm-up", "C2": "C2 free bits",
    "C3": "C3 MMD", "K1": "K1 no variational latent", "K2": "K2 no reconstruction",
    "K3": "K3 no supervision", "K4": "K4 no denoising", "K5": "K5 no cls. warm-up",
    "I1": "I1 KL warm-up", "I2": "I2 free bits", "I3": "I3 MMD instead of KL",
    "I4a": "I4a contrastive, 0.1", "I4b": "I4b contrastive, 0.3",
    "I5a": r"I5a $\beta$ = 0.01", "I5b": r"I5b $\beta$ = 1",
    "A1": "A1 latent 64", "A2": "A2 latent 256", "A3": "A3 reduction 0.5",
    "A4": "A4 reduction 0.9", "A5": "A5 cap 512", "A6": "A6 decoder asymmetry 2",
}
COLLAPSE_LABELS = {"C0": "C0 summed KL", "C1": "C1 = C0 + KL warm-up",
                   "C2": "C2 = C0 + free bits", "C3": "C3 MMD instead of KL",
                   "L2": "L2 per-feature KL (adopted)"}
VERDICT_COLORS = {
    "helps": "#2b8a3e", "hurts": "#c92a2a", "equivalent": "#1c7ed6", "inconclusive": "#868e96",
    "": "#868e96",
}
REFERENCES = {"REF_concat_logit": "Concat + logistic", "REF_pca_logit": "PCA + logistic"}
COLLAPSE_COLORS = {"C0": "#1f77b4", "C1": "#ff7f0e", "C2": "#2ca02c", "C3": "#d62728",
                   "L2": "#9467bd"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    _plt().close(fig)


def _cohorts(summary: pd.DataFrame) -> List[str]:
    order = list(S.FULL_COHORTS)
    present = [c for c in summary["cohort"].dropna().unique()]
    return [c for c in order if c in present] + sorted(set(present) - set(order))


def plot_ladder(summary: pd.DataFrame, out_dir: Path) -> None:
    plt = _plt()
    sub = summary[(summary["metric"] == PRIMARY) & (summary["regime"] == S.MULTI_REGIME)]
    refs = summary[(summary["metric"] == "macro_f1") & summary["arm"].isin(REFERENCES)]
    cohorts = _cohorts(sub)
    if not cohorts:
        return
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.6 * len(cohorts), 3.4), squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        c = sub[sub["cohort"] == cohort].set_index("arm")
        steps = [s for s in LADDER if s in c.index]
        x = np.arange(len(steps))
        ax.errorbar(x, c.loc[steps, "mean"], yerr=c.loc[steps, "std"].fillna(0),
                    marker="o", color="#343a40", capsize=3)
        top = float((c.loc[steps, "mean"] + c.loc[steps, "std"].fillna(0)).max())
        for (arm, label), ls in zip(REFERENCES.items(), ("--", ":")):
            r = refs[(refs["cohort"] == cohort) & (refs["arm"] == arm)]
            if not r.empty:
                y = float(r["mean"].iloc[0])
                top = max(top, y)
                ax.axhline(y, ls=ls, color="#868e96", lw=1, label=label)
        lo, _ = ax.get_ylim()
        ax.set_ylim(lo, top + 0.04 * (top - lo))
        ax.set_xticks(x)
        ax.set_xticklabels([LADDER_LABELS[s] for s in steps], rotation=45, ha="right", fontsize=7)
        ax.set_title(cohort.upper())
        ax.set_ylabel("Test probe macro-F1" if ax is axes[0][0] else "")
    axes[0][0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, out_dir, "fig_ladder")


def plot_unimodal(summary: pd.DataFrame, out_dir: Path) -> None:
    plt = _plt()
    sub = summary[(summary["metric"] == PRIMARY) & summary["arm"].isin(["L0", "L1"])
                  & (summary["regime"] != S.MULTI_REGIME)]
    cohorts = _cohorts(sub)
    if not cohorts:
        return
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.6 * len(cohorts), 3.2), squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        c = sub[sub["cohort"] == cohort]
        assays = [a for a in S.ASSAYS if a in set(c["regime"])]
        x = np.arange(len(assays))
        for off, arm, label in ((-0.2, "L0", "AE"), (0.2, "L1", "VAE")):
            a = c[c["arm"] == arm].set_index("regime").reindex(assays)
            ax.bar(x + off, a["mean"], 0.4, yerr=a["std"].fillna(0), label=label, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels([ASSAY_LABELS.get(a, a) for a in assays], rotation=45, ha="right",
                           fontsize=7)
        ax.set_title(cohort.upper())
    axes[0][0].set_ylabel("Test probe macro-F1")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig_unimodal")


def plot_effects(contrasts: pd.DataFrame, out_dir: Path, margin: float) -> None:
    plt = _plt()
    sub = contrasts[(contrasts["metric"] == PRIMARY)
                    & contrasts["family"].isin(["knockout", "knockin", "collapse", "architecture"])]
    cohorts = _cohorts(sub)
    if not cohorts:
        return
    labels = []
    for arm, ref, _sign, family in S.CONTRASTS:
        if family in ("knockout", "knockin", "collapse", "architecture") and arm not in labels:
            labels.append(arm)
    labels = [a for a in labels if a in set(sub["arm"])]
    from scipy import stats

    family_of = {arm: fam for arm, _r, _s, fam in S.CONTRASTS}
    y = np.arange(len(labels))[::-1]
    breaks = [yi + 0.5 for yi, prev, cur in zip(y[1:], labels[:-1], labels[1:])
              if family_of.get(prev) != family_of.get(cur)]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.2 * len(cohorts), 0.28 * len(labels) + 1.5),
                             sharey=True, squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        c = sub[sub["cohort"] == cohort].set_index("arm")
        ax.axvspan(-margin, margin, color="#e9ecef")
        ax.axvline(0, color="#495057", lw=0.8)
        for b in breaks:
            ax.axhline(b, color="#ced4da", lw=0.6)
        for yi, arm in zip(y, labels):
            if arm not in c.index:
                continue
            row = c.loc[arm]
            n = max(int(row["n_partitions"]), 1)
            tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
            sd = float(row["sd_effect"])
            half = tq * sd / np.sqrt(n) if np.isfinite(sd) else 0.0
            ax.errorbar(float(row["mean_effect"]), yi, xerr=half, fmt="o", ms=4,
                        color=VERDICT_COLORS.get(str(row["verdict"]), "#868e96"), capsize=2)
        ax.set_title(cohort.upper())
        ax.set_xlabel("Effect on probe macro-F1")
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels([EFFECT_LABELS.get(a, a) for a in labels], fontsize=7)
    handles = [plt.Line2D([], [], marker="o", ls="", color=col, label=v)
               for v, col in VERDICT_COLORS.items() if v]
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    # Legend below the panels so it never hides the bottom rows.
    fig.legend(handles=handles, fontsize=7, loc="lower center", ncol=len(handles),
               frameon=False)
    _save(fig, out_dir, "fig_effects")


def plot_collapse_curves(stage_out: Path, out_dir: Path) -> None:
    plt = _plt()
    files = sorted((Path(stage_out) / "curves").glob("*.json"))
    if not files:
        return
    by_arm: Dict[str, List[pd.DataFrame]] = {}
    for f in files:
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        frame = pd.DataFrame(payload.get("epochs") or [])
        if not frame.empty:
            by_arm.setdefault(payload["arm"], []).append(frame)
    keys = [("val_kl_unclamped", "Validation KL, summed (nats)"),
            ("val_recon", "Validation reconstruction")]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.2), squeeze=False)
    for ax, (key, label) in zip(axes[0], keys):
        for arm in ("C0", "C1", "C2", "C3", "L2"):
            frames = [fr[["epoch", key]] for fr in by_arm.get(arm, []) if key in fr]
            if not frames:
                continue
            long = pd.concat(frames)
            # Runs stop early at different epochs; a per-epoch median over the
            # survivors jumps once few runs are left. Plot only epochs that at
            # least half of the arm's runs reached, with the IQR as a band.
            alive = long.groupby("epoch")[key].count()
            keep = alive.index[alive >= 0.5 * len(frames)]
            g = long[long["epoch"].isin(keep)].groupby("epoch")[key]
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            if key == "val_kl_unclamped" and not (med > 0).any():
                continue  # MMD arm: no KL term to show
            color = COLLAPSE_COLORS[arm]  # fixed per arm: panels skip arms
            ax.plot(med.index, med.values, color=color, label=COLLAPSE_LABELS.get(arm, arm))
            ax.fill_between(med.index, q1.values, q3.values, color=color,
                            alpha=0.15, lw=0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        if key == "val_kl_unclamped":
            ax.set_yscale("log")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig_collapse_curves")


def plot_architecture(summary: pd.DataFrame, out_dir: Path) -> None:
    plt = _plt()
    arms = ["BASE", "A1", "A2", "A3", "A4", "A5", "A6"]
    sub = summary[summary["arm"].isin(arms) & (summary["regime"] == S.MULTI_REGIME)]
    cohorts = _cohorts(sub)
    if not cohorts:
        return
    names = {a.id: a.name for a in S.ARMS}
    fig, axes = plt.subplots(1, len(cohorts), figsize=(3.6 * len(cohorts), 3.2), squeeze=False)
    for ax, cohort in zip(axes[0], cohorts):
        c = sub[sub["cohort"] == cohort]
        f1 = c[c["metric"] == PRIMARY].set_index("arm")
        par = c[c["metric"] == "n_params_total"].set_index("arm")
        for arm in arms:
            if arm in f1.index and arm in par.index:
                ax.errorbar(par.loc[arm, "mean"] / 1e6, f1.loc[arm, "mean"],
                            yerr=f1.loc[arm, "std"] if np.isfinite(f1.loc[arm, "std"]) else 0,
                            fmt="o", capsize=2, color="#c92a2a" if arm == "BASE" else "#343a40")
                ax.annotate(names[arm] if arm != "BASE" else "base",
                            (par.loc[arm, "mean"] / 1e6, f1.loc[arm, "mean"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("Parameters (millions)")
        ax.set_title(cohort.upper())
    axes[0][0].set_ylabel("Test probe macro-F1")
    fig.tight_layout()
    _save(fig, out_dir, "fig_architecture")


def run(stage_out: Path, analysis_dir: Path, out_dir: Path = None) -> Path:
    """Write all figures to ``out_dir`` (default ``<stage_out>/figures``)."""
    out_dir = Path(out_dir) if out_dir is not None else Path(stage_out) / "figures"
    summary_path = Path(analysis_dir) / "arm_summary.csv"
    contrasts_path = Path(analysis_dir) / "contrasts.csv"
    if not summary_path.is_file():
        logger.warning("No analysis tables in %s; skipping figures", analysis_dir)
        return out_dir
    summary = pd.read_csv(summary_path)
    try:
        contrasts = pd.read_csv(contrasts_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        contrasts = pd.DataFrame()
    margin = float(S.load_analysis_config().get("equivalence_margin", 0.02))
    for fn, arg in ((plot_ladder, summary), (plot_unimodal, summary),
                    (plot_architecture, summary)):
        try:
            fn(arg, out_dir)
        except Exception:  # noqa: BLE001
            logger.exception("%s failed", fn.__name__)
    if not contrasts.empty:
        try:
            plot_effects(contrasts, out_dir, margin)
        except Exception:  # noqa: BLE001
            logger.exception("plot_effects failed")
    try:
        plot_collapse_curves(stage_out, out_dir)
    except Exception:  # noqa: BLE001
        logger.exception("plot_collapse_curves failed")
    print(f"Figures written to {out_dir}")
    return out_dir


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Ablation figures")
    p.add_argument("--stage-out", required=True, type=Path)
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args()
    run(a.stage_out, a.stage_out / "analysis", a.out_dir)
