"""E0: characterise the PDAC glyco data and build the glyco representations.

Questions answered:
  * which patients have glyco, each context omic and each outcome;
  * how much is missing, and does missingness look like a detection limit (MNAR);
  * are glyco values normalised to the parent protein (the protein confound);
  * how many features each representation (G-raw / G-resid / G-site / G-trait) keeps.

Writes ``<out>/e0/{summary.json, *.csv, REPORT.md}``. Descriptive only: nothing
here is fitted for prediction, so using all samples is fine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pandas as pd
from scipy.stats import spearmanr

from experiments.common.resume import write_json_atomic
from experiments.glyco import features as gf

HERE = Path(__file__).resolve().parent


def load_config() -> Dict:
    return json.loads((HERE / "frozen_config.json").read_text())


def paired_spearman(a: pd.DataFrame, b: pd.DataFrame, min_pairs: int = 15) -> pd.Series:
    """Spearman per shared column, over rows observed in both."""
    rows = a.index.intersection(b.index)
    out = {}
    for col in a.columns.intersection(b.columns):
        x, y = a.loc[rows, col], b.loc[rows, col]
        ok = x.notna() & y.notna()
        if ok.sum() < min_pairs or x[ok].nunique() < 3 or y[ok].nunique() < 3:
            continue
        out[col] = spearmanr(x[ok], y[ok]).statistic
    return pd.Series(out, dtype=float)


def q(series: pd.Series) -> Dict[str, float]:
    s = pd.Series(series).dropna()
    if s.empty:
        return {"n": 0}
    return {"n": int(len(s)), "mean": float(s.mean()),
            "q05": float(s.quantile(.05)), "q25": float(s.quantile(.25)),
            "median": float(s.median()), "q75": float(s.quantile(.75)),
            "q95": float(s.quantile(.95))}


def run(out_root: Path) -> Dict:
    cfg = load_config()
    c0, shared = cfg["e0"], cfg["shared"]
    out = out_root / "e0"
    out.mkdir(parents=True, exist_ok=True)

    raw_table = gf.load_pdac_glyco(shared["tissue"])
    table = gf.filter_glycopeptides(raw_table, c0["glycopeptide_min_coverage"])
    context = {m: gf.load_pdac_omic(m) for m in shared["context_modalities"]}
    extra = {m: gf.load_pdac_omic(m) for m in ("methylation_tumor", "mirna_tumor")}
    clin = gf.load_pdac_clinical()
    outcomes = gf.pdac_outcomes(clin)
    glyco_ids = table.values.index
    rv = raw_table.values
    raw_median = rv.median(axis=0)
    raw_outliers = raw_median.abs() > c0["outlier_row_abs_median"]

    # ---- 1. overlap ------------------------------------------------------
    overlap = {"glyco": len(glyco_ids)}
    for name, df in {**context, **extra}.items():
        overlap[f"glyco & {name}"] = int(len(glyco_ids.intersection(df.index)))
    all_ctx = glyco_ids
    for df in context.values():
        all_ctx = all_ctx.intersection(df.index)
    overlap["glyco & all context"] = int(len(all_ctx))
    oc = outcomes.reindex(all_ctx)
    outcome_counts = {
        "os_event (deceased/living)": f"{int((oc.os_event == 1).sum())}/{int((oc.os_event == 0).sum())}",
        "os_time available": int(oc.os_time_days.notna().sum()),
        "lost_to_follow_up=Yes": int((clin.reindex(all_ctx)["is_this_patient_lost_to_follow_up"] == "Yes").sum()),
        "pN_positive (N+/N0)": f"{int((oc.pN_positive == 1).sum())}/{int((oc.pN_positive == 0).sum())}",
        "lvi_present (yes/no)": f"{int((oc.lvi_present == 1).sum())}/{int((oc.lvi_present == 0).sum())}",
        "pni_present (yes/no)": f"{int((oc.pni_present == 1).sum())}/{int((oc.pni_present == 0).sum())}",
        "stage_III_IV (yes/no)": f"{int((oc.stage_III_IV == 1).sum())}/{int((oc.stage_III_IV == 0).sum())}",
    }

    # ---- 2. glyco description ------------------------------------------
    rmeta = raw_table.meta
    raw_obs = rv.notna().mean(axis=0)
    v, meta = table.values, table.meta
    obs_frac = v.notna().mean(axis=0)
    desc = {
        "n_glycopeptides": int(rv.shape[1]),
        "n_backbones": int(rmeta.peptide.nunique()),
        "n_genes": int(rmeta.gene.nunique()),
        "n_compositions": int(rmeta.composition.nunique()),
        "missing_fraction_overall": float(rv.isna().mean().mean()),
        "glycopeptide_observed_fraction": q(raw_obs),
        "glycopeptides_observed_ge50pct": int((raw_obs >= .5).sum()),
        "glycopeptides_observed_ge80pct": int((raw_obs >= .8).sum()),
        "per_sample_observed_count": q(rv.notna().sum(axis=1)),
        "per_sample_median_value": q(rv.median(axis=1)),
        "per_glycopeptide_median_value": q(raw_median),
        "outlier_rows_abs_median_gt": {
            "threshold": c0["outlier_row_abs_median"],
            "n": int(raw_outliers.sum()),
            "max_observed_samples": int(rv.loc[:, raw_outliers].notna().sum().max()),
        },
        "after_coverage_filter": {
            "min_coverage": c0["glycopeptide_min_coverage"],
            "n_glycopeptides": int(v.shape[1]),
            "n_backbones": int(meta.peptide.nunique()),
            "n_genes": int(meta.gene.nunique()),
            "outlier_rows_remaining": int((v.median(axis=0).abs() > c0["outlier_row_abs_median"]).sum()),
        },
        "class_counts": {c: int(rmeta[c].sum()) for c in gf.TRAIT_CLASSES},
        "class_counts_after_filter": {c: int(meta[c].sum()) for c in gf.TRAIT_CLASSES},
    }
    top_comps = meta.composition.value_counts().head(15)

    # ---- 3. MNAR --------------------------------------------------------
    mean_obs = v.mean(axis=0)
    ok = mean_obs.notna()
    mnar_row = spearmanr(obs_frac[ok], mean_obs[ok]).statistic
    g_raw = gf.gene_level(table)
    genes = meta.loc[v.columns, "gene"].values
    det_frac_gene = v.notna().T.groupby(genes).mean().T
    protein = context["protein_tumor"]
    rna = context["rnaseq_tumor"]
    mnar_gene = paired_spearman(det_frac_gene, protein)
    mnar = {
        "spearman_rowObservedFraction_vs_rowMeanValue": float(mnar_row),
        "per_gene_spearman_detectedFraction_vs_protein": q(mnar_gene),
        "interpretation": ("positive values: glycopeptides of a gene are detected more "
                           "often in samples where its protein is more abundant "
                           "(detection-limit missingness)"),
    }

    # ---- 4. protein confound -------------------------------------------
    rho_raw_prot = paired_spearman(g_raw, protein)
    rho_raw_rna = paired_spearman(g_raw, rna)
    site = gf.within_site_centered(table, c0["site_min_forms"])
    trait_gene = gf.trait_scores_gene(site, meta, c0["trait_gene_min_obs"])
    trait_gene_cov = gf.coverage_filter(trait_gene, cfg["e1"]["target_min_coverage"])
    tg_gene = pd.Index([c.split("|")[0] for c in trait_gene_cov.columns])
    prot_for_tg = protein.reindex(columns=tg_gene)
    prot_for_tg.columns = trait_gene_cov.columns
    rho_trait_prot = paired_spearman(trait_gene_cov, prot_for_tg)
    resid = gf.ProteinResidualizer(cfg["e1"]["residualizer_min_pairs"]).fit(g_raw, protein)
    g_resid_insample = resid.transform(g_raw, protein)
    rho_resid_rna = paired_spearman(g_resid_insample, rna)
    confound = {
        "G-raw_vs_protein": q(rho_raw_prot),
        "G-raw_vs_protein_frac_rho_gt_0.5": float((rho_raw_prot > .5).mean()),
        "G-raw_vs_rnaseq": q(rho_raw_rna),
        "G-trait-gene_vs_protein": q(rho_trait_prot),
        "G-resid(in-sample)_vs_rnaseq": q(rho_resid_rna),
        "verdict": ("glyco is NOT protein-normalised"
                    if rho_raw_prot.median() > 0.3 else
                    "glyco looks largely protein-independent"),
    }
    pd.DataFrame({"G-raw_vs_protein": rho_raw_prot, "G-raw_vs_rnaseq": rho_raw_rna,
                  "detected_fraction_vs_protein": mnar_gene}).to_csv(out / "per_gene_correlations.csv")

    # ---- 5. representation sizes ---------------------------------------
    cov = cfg["e1"]["target_min_coverage"]
    trait_global = gf.trait_scores_global(site, meta, c0["trait_global_min_obs"])
    sizes = {
        "G-raw genes (all)": int(g_raw.shape[1]),
        f"G-raw genes (coverage>={cov})": int(gf.coverage_filter(g_raw, cov).shape[1]),
        "G-resid genes with parent protein (coverage-filtered)": int(len(
            [g for g in gf.coverage_filter(g_raw, cov).columns if g in protein.columns])),
        f"G-site glycopeptides (coverage>={cfg['e1']['glyco_site_min_coverage']})": int(
            gf.coverage_filter(site, cfg["e1"]["glyco_site_min_coverage"]).shape[1]),
        "G-trait global classes": int(trait_global.notna().all().sum()),
        f"G-trait gene|class (coverage>={cov})": int(trait_gene_cov.shape[1]),
    }
    trait_global.to_csv(out / "trait_scores_global.csv")
    tg_corr = trait_global.corr(method="spearman")
    tg_corr.to_csv(out / "trait_scores_global_spearman.csv")

    summary = {"protocol": cfg["protocol"], "overlap": overlap, "outcomes": outcome_counts,
               "glyco": desc, "top_compositions": top_comps.to_dict(),
               "mnar": mnar, "protein_confound": confound, "representation_sizes": sizes}
    write_json_atomic(out / "summary.json", summary)
    (out / "REPORT.md").write_text(render_report(summary, tg_corr))
    return summary


def df_to_md(df: pd.DataFrame) -> str:
    """Minimal markdown table (avoids a tabulate dependency)."""
    head = "| | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|---|" + "---:|" * len(df.columns)
    body = ["| " + str(i) + " | " + " | ".join(f"{x:.2f}" if isinstance(x, float) else str(x)
                                             for x in row) + " |"
            for i, row in zip(df.index, df.values)]
    return "\n".join([head, sep, *body])


def _fmt_q(d: Dict) -> str:
    if not d.get("n"):
        return "n/a"
    return (f"median {d['median']:.2f} (IQR {d['q25']:.2f} to {d['q75']:.2f}; "
            f"5–95% {d['q05']:.2f} to {d['q95']:.2f}; n={d['n']})")


def render_report(s: Dict, tg_corr: pd.DataFrame) -> str:
    g, m, c = s["glyco"], s["mnar"], s["protein_confound"]
    lines = ["# E0: PDAC glyco characterisation", "",
             f"Protocol `{s['protocol']}`. Generated by `experiments/glyco/e0_characterize.py`.", "",
             "## Sample overlap (tumour)", "", "| Set | n |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in s["overlap"].items()]
    lines += ["", "Outcomes within *glyco & all context*:", "", "| Outcome | count |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in s["outcomes"].items()]
    lines += ["", "## Glyco table", "",
              f"- {g['n_glycopeptides']} glycopeptides on {g['n_backbones']} peptide backbones, "
              f"{g['n_genes']} genes, {g['n_compositions']} glycan compositions.",
              f"- Missing overall: {g['missing_fraction_overall']:.1%}. Observed in ≥50% of "
              f"samples: {g['glycopeptides_observed_ge50pct']}; ≥80%: {g['glycopeptides_observed_ge80pct']}.",
              f"- Per-sample median value: {_fmt_q(g['per_sample_median_value'])} "
              "→ values are per-sample median-centred log2 ratios.",
              f"- Per-glycopeptide median: {_fmt_q(g['per_glycopeptide_median_value'])}; "
              f"rows with |median| > {g['outlier_rows_abs_median_gt']['threshold']}: "
              f"{g['outlier_rows_abs_median_gt']['n']}, all observed in ≤"
              f"{g['outlier_rows_abs_median_gt']['max_observed_samples']} samples.",
              f"- **Coverage filter** (glycopeptide observed in ≥"
              f"{g['after_coverage_filter']['min_coverage']:.0%} of samples, applied before every "
              f"representation): {g['after_coverage_filter']['n_glycopeptides']} glycopeptides, "
              f"{g['after_coverage_filter']['n_backbones']} backbones, "
              f"{g['after_coverage_filter']['n_genes']} genes; outlier rows left: "
              f"{g['after_coverage_filter']['outlier_rows_remaining']}.", "",
              "| Glycan class | all | after filter |", "|---|---:|---:|"]
    lines += [f"| {k} | {v} | {g['class_counts_after_filter'][k]} |" for k, v in g["class_counts"].items()]
    lines += ["", "## Missingness (MNAR check)", "",
              f"- Spearman(observed fraction, mean observed value) across glycopeptides: "
              f"{m['spearman_rowObservedFraction_vs_rowMeanValue']:.2f}.",
              f"- Per gene, Spearman(detected fraction of its glycopeptides, protein) across samples: "
              f"{_fmt_q(m['per_gene_spearman_detectedFraction_vs_protein'])}.",
              f"- Reading: {m['interpretation']}.", "",
              "## Protein confound", "",
              f"- G-raw vs parent protein: {_fmt_q(c['G-raw_vs_protein'])}; "
              f"share of genes with ρ > 0.5: {c['G-raw_vs_protein_frac_rho_gt_0.5']:.1%}.",
              f"- G-raw vs mRNA: {_fmt_q(c['G-raw_vs_rnaseq'])}.",
              f"- G-trait (gene|class, within-site centred) vs protein: {_fmt_q(c['G-trait-gene_vs_protein'])}.",
              f"- G-resid (in-sample fit) vs mRNA: {_fmt_q(c['G-resid(in-sample)_vs_rnaseq'])}.",
              f"- **Verdict: {c['verdict']}.**", "",
              "## Representation sizes", "", "| Representation | features |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in s["representation_sizes"].items()]
    lines += ["", "## Global trait scores: Spearman between classes", "",
              df_to_md(tg_corr.round(2)), ""]
    return "\n".join(lines)
