"""E3: paired tumour-vs-normal screen for cell-surface glyco candidates.

Pre-registered in ``frozen_config.json["e3"]``.

For each of the 67 patients with both tumour and normal-adjacent glyco, compute
paired deltas (tumour − normal, log2) per feature and test them with a Wilcoxon
signed-rank test (BH FDR within representation):

  G-raw         gene-level glyco: does the glycoprotein go up?
  G-stoich      G-raw minus the sample-median-centred parent protein; the paired
                delta is ΔG − ΔP: does glycosylation per unit protein go up?
  G-site        within-site-centred glycoform: does a site's glycan composition shift?
  G-trait-gene  per-(gene, glycan class) mean of G-site
  G-trait       the 7 global glycan-class scores (descriptive)

A *tumour-up hit* passes q, effect-size and prevalence thresholds. Hits are then
annotated, not filtered, by:

* surface localisation (UniProt subcellular location; needs the annotation file,
  see :func:`fetch_uniprot_annotation`);
* stroma tracking (Spearman of the feature in tumours with an RNA CAF score);
* replication (tumours without a paired normal vs all normals, one-sided MWU);
* E1 predictability and E2 overall-survival association, where available.

Genes are tiered (config ``tiers``): tier 1 = surface + glycosylation-specific
tumour-up change, tier 2 = surface + change that follows the protein. A
secondary analysis lists glycopeptides detected in tumours but rarely in normals.

Writes ``<out>/e3/``.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, spearmanr, wilcoxon

from experiments.common.resume import write_json_atomic
from experiments.glyco import features as gf
from experiments.glyco.e0_characterize import df_to_md, load_config
from experiments.glyco.survival import bh_fdr

GLYCO_SPECIFIC_DEFAULT = ("G-stoich", "G-site", "G-trait-gene")
UNIPROT_URL = (
    "https://rest.uniprot.org/uniprotkb/stream?format=tsv"
    "&fields=accession,gene_primary,gene_synonym,cc_subcellular_location"
    "&query=%28organism_id%3A9606%29%20AND%20%28reviewed%3Atrue%29"
)


# ---------------------------------------------------------------------------
# Data and representations
# ---------------------------------------------------------------------------

def _center_protein(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract each sample's median (puts protein on the glyco log2-ratio footing)."""
    return df.sub(df.median(axis=1), axis=0)


def build_representations(cfg: Dict) -> Dict:
    e0, e3 = cfg["e0"], cfg["e3"]
    tum = gf.load_pdac_glyco("tumor")
    nor = gf.load_pdac_glyco("normal")
    # Same missingness-only filter as every other experiment (defined on tumours).
    tum = gf.filter_glycopeptides(tum, e3["glycopeptide_min_coverage"])
    nor = gf.GlycoTable(values=nor.values.reindex(columns=tum.values.columns),
                        meta=tum.meta)
    prot_t = _center_protein(gf.load_pdac_omic("protein_tumor"))
    prot_n = _center_protein(gf.load_pdac_omic("protein_normal"))

    reps: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    raw_t, raw_n = gf.gene_level(tum), gf.gene_level(nor)
    reps["G-raw"] = (raw_t, raw_n)
    genes = raw_t.columns.intersection(prot_t.columns)
    reps["G-stoich"] = (raw_t[genes] - prot_t.reindex(raw_t.index)[genes],
                        raw_n[genes] - prot_n.reindex(raw_n.index)[genes])
    site_t = gf.within_site_centered(tum, e0["site_min_forms"])
    site_n = gf.within_site_centered(nor, e0["site_min_forms"])
    reps["G-site"] = (site_t, site_n)
    reps["G-trait-gene"] = (
        gf.trait_scores_gene(site_t, tum.meta, e0["trait_gene_min_obs"]),
        gf.trait_scores_gene(site_n, tum.meta, e0["trait_gene_min_obs"]))
    reps["G-trait"] = (
        gf.trait_scores_global(site_t, tum.meta, e0["trait_global_min_obs"]),
        gf.trait_scores_global(site_n, tum.meta, e0["trait_global_min_obs"]))
    reps["protein"] = (prot_t, prot_n)

    pairs = sorted(set(tum.values.index) & set(nor.values.index))
    unpaired_t = sorted(set(tum.values.index) - set(pairs))
    return {"reps": reps, "tumor": tum, "normal": nor, "pairs": pairs,
            "unpaired_tumors": unpaired_t, "normals": sorted(nor.values.index)}


def gene_of(rep: str, feature: str, meta: pd.DataFrame) -> Optional[str]:
    if rep in ("G-raw", "G-stoich", "protein"):
        return feature
    if rep == "G-site":
        return str(meta.loc[feature, "gene"]) if feature in meta.index else None
    if rep == "G-trait-gene":
        return feature.split("|", 1)[0]
    return None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def paired_test(t_df: pd.DataFrame, n_df: pd.DataFrame, pairs: List[str],
                min_pairs: int) -> pd.DataFrame:
    """Per column: paired delta summary and two-sided Wilcoxon signed-rank p."""
    cols = t_df.columns.intersection(n_df.columns)
    delta = (t_df.reindex(index=pairs, columns=cols)
             - n_df.reindex(index=pairs, columns=cols))
    rows = {}
    for col in cols:
        d = delta[col].dropna().values
        if len(d) < min_pairs:
            continue
        if np.all(d == 0):
            p = 1.0
        else:
            p = float(wilcoxon(d).pvalue)
        rows[col] = {"n_pairs": len(d), "median_delta": float(np.median(d)),
                     "mean_delta": float(d.mean()), "frac_up": float((d > 0).mean()),
                     "p": p}
    out = pd.DataFrame.from_dict(rows, orient="index")
    if len(out):
        out["q"] = bh_fdr(out["p"].values)
    return out


def tumor_up_hits(res: pd.DataFrame, cfg: Dict) -> pd.Series:
    e3 = cfg["e3"]
    return ((res["q"] < e3["max_fdr"])
            & (res["median_delta"] >= e3["min_median_log2fc"])
            & (res["frac_up"] >= e3["min_frac_tumor_up"]))


def tumor_down_hits(res: pd.DataFrame, cfg: Dict) -> pd.Series:
    e3 = cfg["e3"]
    return ((res["q"] < e3["max_fdr"])
            & (res["median_delta"] <= -e3["min_median_log2fc"])
            & (res["frac_up"] <= 1 - e3["min_frac_tumor_up"]))


def replication_p(t_df: pd.DataFrame, n_df: pd.DataFrame, tumors: List[str],
                  normals: List[str], features: Iterable[str]) -> pd.Series:
    """One-sided MWU (tumour > normal) on samples disjoint from the paired tumours."""
    out = {}
    for f in features:
        a = t_df.reindex(tumors)[f].dropna().values
        b = n_df.reindex(normals)[f].dropna().values
        if len(a) < 5 or len(b) < 5:
            out[f] = np.nan
            continue
        out[f] = float(mannwhitneyu(a, b, alternative="greater").pvalue)
    return pd.Series(out, dtype=float)


def detection_specific(tum: gf.GlycoTable, nor: gf.GlycoTable, pairs: List[str],
                       cfg: Dict) -> pd.DataFrame:
    """Glycopeptides seen in tumours but rarely in normals (paired presence)."""
    ds = cfg["e3"]["detection_specific"]
    t = tum.values.loc[pairs].notna()
    n = nor.values.loc[pairs].notna()
    b = (t & ~n).sum(axis=0)   # tumour only
    c = (~t & n).sum(axis=0)   # normal only
    p = np.array([binomtest(int(bi), int(bi + ci), 0.5).pvalue if bi + ci else 1.0
                  for bi, ci in zip(b.values, c.values)])
    out = pd.DataFrame({"tumor_detect": t.mean(axis=0), "normal_detect": n.mean(axis=0),
                        "tumor_only": b, "normal_only": c, "p": p},
                       index=t.columns)
    out["q"] = bh_fdr(out["p"].values)
    out["gene"] = tum.meta.loc[out.index, "gene"].values
    out["composition"] = tum.meta.loc[out.index, "composition"].values
    out["hit"] = ((out["q"] < ds["max_fdr"]) & (out["tumor_only"] > out["normal_only"])
                  & (out["tumor_detect"] >= ds["min_tumor_detect"])
                  & (out["normal_detect"] <= ds["max_normal_detect"]))
    return out


# ---------------------------------------------------------------------------
# Stroma
# ---------------------------------------------------------------------------

def parse_fraction(series: pd.Series) -> pd.Series:
    """Pathology fractions are ``'75;55;53'`` (one value per slide): take the mean."""
    def one(v):
        nums = [float(x) for x in str(v).replace(",", ";").split(";")
                if x.strip().replace(".", "", 1).isdigit()]
        return float(np.mean(nums)) if nums else np.nan
    return series.map(one)


def stromal_score(rna: pd.DataFrame, genes: List[str]) -> pd.Series:
    sub = rna.reindex(columns=[g for g in genes if g in rna.columns])
    z = (sub - sub.mean()) / sub.std(ddof=0)
    return z.mean(axis=1)


def spearman_cols(df: pd.DataFrame, score: pd.Series, features: Iterable[str],
                  min_n: int = 20) -> pd.Series:
    out = {}
    s = score.reindex(df.index)
    for f in features:
        ok = df[f].notna() & s.notna()
        out[f] = (float(spearmanr(df.loc[ok, f], s[ok])[0])
                  if ok.sum() >= min_n else np.nan)
    return pd.Series(out, dtype=float)


# ---------------------------------------------------------------------------
# Surface annotation
# ---------------------------------------------------------------------------

def fetch_uniprot_annotation(path: Path) -> Path:
    """Download reviewed human UniProt entries (gene, subcellular location) as TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with urllib.request.urlopen(UNIPROT_URL, timeout=300) as r, open(tmp, "wb") as fh:
        fh.write(r.read())
    tmp.replace(path)
    return path


def classify_location(text: str, surface_terms: Iterable[str],
                      secreted_terms: Iterable[str]) -> str:
    t = str(text).lower() if isinstance(text, str) else ""
    surf = any(term in t for term in surface_terms)
    sec = any(term in t for term in secreted_terms)
    if surf and sec:
        return "surface+secreted"
    if surf:
        return "surface"
    if sec:
        return "secreted"
    return "other" if t else "unannotated"


def load_surface_annotation(path: Path, cfg: Dict) -> Optional[pd.Series]:
    """Gene -> location class, or ``None`` if the file is missing."""
    if not path.is_file():
        return None
    sa = cfg["e3"]["surface_annotation"]
    df = pd.read_csv(path, sep="\t", dtype=str)
    gene_col = next(c for c in df.columns
                    if c.lower().startswith("gene names (primary"))
    loc_col = next(c for c in df.columns if "subcellular location" in c.lower())
    out: Dict[str, str] = {}
    rank = {"surface": 3, "surface+secreted": 2, "secreted": 1, "other": 0,
            "unannotated": -1}
    for gene_field, loc in zip(df[gene_col].fillna(""), df[loc_col]):
        cls = classify_location(loc, sa["surface_terms"], sa["secreted_terms"])
        for g in str(gene_field).replace(";", " ").split():
            if g not in out or rank[cls] > rank[out[g]]:
                out[g] = cls
    return pd.Series(out, name="location")


def is_surface(loc: Optional[str]) -> Optional[bool]:
    if loc is None or (isinstance(loc, float) and np.isnan(loc)):
        return None
    return loc in ("surface", "surface+secreted")


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _prior_annotations(out_root: Path) -> Tuple[Dict, Dict]:
    """E1 R^2 (ctx_all) and E2 OS score tests, keyed by (rep, feature)."""
    e1, e2 = {}, {}
    p1 = out_root / "e1" / "per_feature.csv"
    if p1.is_file():
        df = pd.read_csv(p1)
        df = df[df["variant"] == "ctx_all"]
        e1 = {(t, f): r for t, f, r in zip(df["target"], df["feature"], df["r2_mean"])}
    for rep in ("G-site", "G-trait-gene", "G-resid", "G-trait"):
        p2 = out_root / "e2" / f"attribution_{rep}.csv"
        if p2.is_file():
            df = pd.read_csv(p2, index_col=0)
            e2.update({(rep, f): (z, q) for f, z, q in
                       zip(df.index, df["score_z"], df["q"])})
    return e1, e2


def assemble_hits(data: Dict, results: Dict[str, pd.DataFrame], cfg: Dict,
                  surface: Optional[pd.Series], stroma: pd.Series,
                  out_root: Path) -> pd.DataFrame:
    e3 = cfg["e3"]
    meta = data["tumor"].meta
    prot = results["protein"]
    stoich = results["G-stoich"]
    e1, e2 = _prior_annotations(out_root)
    rows = []
    for rep in ("G-raw", "G-stoich", "G-site", "G-trait-gene"):
        res = results[rep]
        t_df, n_df = data["reps"][rep]
        hits = res.index[tumor_up_hits(res, cfg)]
        if len(hits) == 0:
            continue
        rho = spearman_cols(t_df, stroma, hits)
        rep_p = replication_p(t_df, n_df, data["unpaired_tumors"],
                              data["normals"], hits)
        for f in hits:
            gene = gene_of(rep, f, meta)
            loc = surface.get(gene) if surface is not None else None
            e1_key = ("G-raw" if rep in ("G-raw", "G-stoich") else rep, f)
            e2_key = ("G-resid", gene) if rep in ("G-raw", "G-stoich") else (rep, f)
            z, q2 = e2.get(e2_key, (np.nan, np.nan))
            rows.append({
                "representation": rep, "feature": f, "gene": gene,
                "composition": meta.loc[f, "composition"] if rep == "G-site" else "",
                "n_pairs": int(res.at[f, "n_pairs"]),
                "median_log2fc": res.at[f, "median_delta"],
                "frac_up": res.at[f, "frac_up"], "q": res.at[f, "q"],
                "protein_log2fc": prot["median_delta"].get(gene, np.nan),
                "protein_q": prot["q"].get(gene, np.nan),
                "stoich_log2fc": stoich["median_delta"].get(gene, np.nan),
                "stoich_q": stoich["q"].get(gene, np.nan),
                "stroma_rho": rho.get(f, np.nan),
                "stroma_tracking": bool(rho.get(f, 0) >= e3["stroma"]["tracking_rho"]),
                "replication_p": rep_p.get(f, np.nan),
                "location": loc if loc is not None else "",
                "e1_r2": e1.get(e1_key, np.nan),
                "e2_os_z": z, "e2_os_q": q2,
            })
    return pd.DataFrame(rows)


def tier_genes(hits: pd.DataFrame, cfg: Dict, surface_known: bool) -> pd.DataFrame:
    """Gene-level tiers from the hit table (see config ``tiers``)."""
    if hits.empty:
        return pd.DataFrame(columns=["gene", "tier"])
    specific = set(cfg["e3"].get("glyco_specific_representations",
                                 GLYCO_SPECIFIC_DEFAULT))
    rows = []
    for gene, g in hits.groupby("gene"):
        clean = g[~g["stroma_tracking"]]
        spec_clean = clean["representation"].isin(specific).any()
        raw_clean = (clean["representation"] == "G-raw").any()
        spec_any = g["representation"].isin(specific).any()
        if spec_clean:
            provisional = "tier1"
        elif raw_clean:
            provisional = "tier2"
        else:
            provisional = "stroma-tier1" if spec_any else "stroma-tier2"
        loc = g["location"].iloc[0]
        surf = is_surface(loc) if surface_known else None
        tier = provisional if surf else ("not-surface" if surf is False else "pending")
        best = g.sort_values("q").iloc[0]
        rows.append({
            "gene": gene, "tier": tier, "tier_if_surface": provisional,
            "location": loc, "n_hits": len(g),
            "representations": ",".join(sorted(g["representation"].unique())),
            "best_feature": best["feature"], "best_log2fc": best["median_log2fc"],
            "best_q": best["q"], "protein_log2fc": best["protein_log2fc"],
            "stoich_log2fc": best["stoich_log2fc"],
            "max_stroma_rho": g["stroma_rho"].max(),
            "replicated_frac": float((g["replication_p"] < 0.05).mean()),
            "e2_os_z": g["e2_os_z"].iloc[0] if g["e2_os_z"].notna().any() else np.nan,
        })
    order = {"tier1": 0, "tier2": 1, "stroma-tier1": 2, "stroma-tier2": 3,
             "pending": 4, "not-surface": 5}
    df = pd.DataFrame(rows)
    df["_o"] = df["tier"].map(order)
    return df.sort_values(["_o", "best_q"]).drop(columns="_o").reset_index(drop=True)


def positive_controls(results: Dict[str, pd.DataFrame],
                      cfg: Dict) -> Tuple[pd.DataFrame, Dict]:
    pc = cfg["e3"]["positive_controls"]
    raw, prot = results["G-raw"], results["protein"]
    rows = []
    for g in pc["genes"]:
        if g not in raw.index:
            rows.append({"gene": g, "present": False})
            continue
        rows.append({"gene": g, "present": True,
                     "median_log2fc": raw.at[g, "median_delta"],
                     "frac_up": raw.at[g, "frac_up"], "q": raw.at[g, "q"],
                     "protein_log2fc": prot["median_delta"].get(g, np.nan),
                     "passes": bool(raw.at[g, "median_delta"] > 0
                                    and raw.at[g, "q"] < cfg["e3"]["max_fdr"])})
    df = pd.DataFrame(rows).set_index("gene")
    present = df[df["present"]]
    n_pass = int(present["passes"].sum()) if len(present) else 0
    frac = n_pass / len(present) if len(present) else float("nan")
    verdict = {"n_present": int(len(present)), "n_pass": n_pass, "frac_pass": frac,
               "pass": bool(frac >= pc["pass_fraction"])}
    return df, verdict


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _fmt(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df[cols].copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else
                                (f"{v:.1e}" if 0 < abs(v) < 1e-3 else f"{v:.2f}"))
    return out


def render_report(s: Dict, counts: pd.DataFrame, trait: pd.DataFrame,
                  controls: pd.DataFrame, genes: pd.DataFrame,
                  det: pd.DataFrame) -> str:
    e3 = s["config"]
    lines = [
        "# E3: paired tumour-vs-normal screen for cell-surface glyco candidates", "",
        f"Protocol `{s['protocol']}`. Generated by "
        "`experiments/glyco/e3_candidates.py`.",
        "", f"Patients with tumour and normal glyco: **{s['n_pairs']}**. "
        f"Replication set: {s['n_unpaired_tumors']} tumours without a paired normal "
        f"vs {s['n_normals']} normals (one-sided MWU).", "",
        f"Tumour-up hit: q < {e3['max_fdr']}, "
        f"median log2FC ≥ {e3['min_median_log2fc']}, "
        f"≥ {e3['min_frac_tumor_up']:.0%} of pairs up.", "",
        "## Positive controls (paired comparison sanity check)", "",
        f"{s['controls']['n_pass']}/{s['controls']['n_present']} present controls are "
        f"tumour-up at q < {e3['max_fdr']} → "
        f"**{'PASS' if s['controls']['pass'] else 'FAIL'}**"
        f" (needs ≥ {e3['positive_controls']['pass_fraction']:.0%}).", "",
        df_to_md(_fmt(controls[controls["present"]],
                      ["median_log2fc", "frac_up", "q", "protein_log2fc"])), "",
        "Absent from the filtered glyco data: "
        + (", ".join(controls.index[~controls["present"]]) or "none") + ".", "",
        "## Features tested and hits per representation", "",
        df_to_md(counts), "",
        "## Global glycan traits (tumour − normal)", "",
        df_to_md(_fmt(trait, ["n_pairs", "median_delta", "frac_up", "q"])), "",
        "## Stroma check", "",
        f"RNA stromal score vs pathology stromal fraction: Spearman ρ = "
        f"{s['stroma']['rho_vs_pathology']:.2f} (n = {s['stroma']['n']}). "
        f"Hits with ρ ≥ {e3['stroma']['tracking_rho']} "
        "against the score in tumours are "
        f"flagged stroma-tracking: {s['stroma']['n_tracking_hits']}/{s['n_hits']}.", "",
        "## Candidate genes", "",
    ]
    if not s["surface_available"]:
        lines += ["**Surface annotation not available yet**: tiers are provisional "
                  "(`tier_if_surface`). Run with `--fetch-annotation` to add UniProt "
                  "locations.", ""]
    tier_counts = genes["tier"].value_counts().to_dict() if len(genes) else {}
    lines += [f"Gene tiers: {tier_counts}", ""]
    show = genes if s["surface_available"] else genes
    head = show[show["tier"].isin(["tier1", "tier2", "pending"])].head(40)
    if len(head):
        lines += [df_to_md(_fmt(head.set_index("gene"), [
            "tier", "tier_if_surface", "location", "representations", "best_log2fc",
            "best_q", "protein_log2fc", "stoich_log2fc", "max_stroma_rho",
            "replicated_frac", "e2_os_z"])), ""]
    lines += [f"Replication among hits: {s['replication_rate']:.0%} at p < 0.05.", "",
              "## Secondary: tumour-specific detection", "",
              f"{int(det['hit'].sum())} glycopeptides on "
              f"{det.loc[det['hit'], 'gene'].nunique()} genes are detected in ≥ "
              f"{e3['detection_specific']['min_tumor_detect']:.0%} "
              "of paired tumours but "
              f"≤ {e3['detection_specific']['max_normal_detect']:.0%} of normals "
              "(exact McNemar, BH q < 0.05).", ""]
    top = det[det["hit"]].sort_values("q").head(20)
    if len(top):
        lines += [df_to_md(_fmt(top, ["gene", "composition", "tumor_detect",
                                      "normal_detect", "q"])), ""]
    lines += ["## Caveats", "",
              "- Normal-adjacent pancreas in PDAC is often inflamed or atrophic; "
              "'normal' is a reference, not healthy tissue.",
              "- Values are per-sample median-centred log2 ratios: deltas are relative "
              "to each sample's median, not absolute abundance.",
              "- Tumour-up does not mean tumour-cell-specific: the stroma flag and the "
              "pathology-validated score are the only compartment evidence.",
              "- Surface localisation is from annotation, not measured; glycan "
              "compositions carry no linkage information.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(out_root: Path, fetch_annotation: bool = False) -> Dict:
    cfg = load_config()
    e3 = cfg["e3"]
    out = out_root / "e3"
    out.mkdir(parents=True, exist_ok=True)
    ann_path = out_root / e3["surface_annotation"]["path"]
    if fetch_annotation and not ann_path.is_file():
        fetch_uniprot_annotation(ann_path)
    surface = load_surface_annotation(ann_path, cfg)

    data = build_representations(cfg)
    pairs = data["pairs"]
    results = {}
    counts = []
    for rep, (t_df, n_df) in data["reps"].items():
        res = paired_test(t_df, n_df, pairs, e3["min_pairs"])
        results[rep] = res
        res.to_csv(out / f"paired_{rep}.csv")
        if rep == "protein":
            continue
        counts.append({"representation": rep, "tested": len(res),
                       "tumor_up": int(tumor_up_hits(res, cfg).sum()),
                       "tumor_down": int(tumor_down_hits(res, cfg).sum()),
                       "q<0.05 any direction": int((res["q"] < e3["max_fdr"]).sum())})
    counts_df = pd.DataFrame(counts).set_index("representation")

    clin = gf.load_pdac_clinical()
    rna = gf.load_pdac_omic("rnaseq_tumor")
    score = stromal_score(rna, e3["stroma"]["rna_stromal_genes"])
    path_frac = parse_fraction(clin["Stromal_fraction"]).reindex(score.index)
    ok = score.notna() & path_frac.notna()
    rho_path = float(spearmanr(score[ok], path_frac[ok])[0])

    hits = assemble_hits(data, results, cfg, surface, score, out_root)
    hits.to_csv(out / "hits.csv", index=False)
    genes = tier_genes(hits, cfg, surface is not None)
    genes.to_csv(out / "candidate_genes.csv", index=False)
    controls, ctrl_verdict = positive_controls(results, cfg)
    controls.to_csv(out / "positive_controls.csv")
    det = detection_specific(data["tumor"], data["normal"], pairs, cfg)
    det.to_csv(out / "detection_specific.csv")

    summary = {
        "protocol": cfg["protocol"], "config": e3,
        "n_pairs": len(pairs), "n_unpaired_tumors": len(data["unpaired_tumors"]),
        "n_normals": len(data["normals"]),
        "counts": counts_df.reset_index().to_dict(orient="records"),
        "controls": ctrl_verdict,
        "stroma": {"rho_vs_pathology": rho_path, "n": int(ok.sum()),
                   "n_tracking_hits": (int(hits["stroma_tracking"].sum())
                                       if len(hits) else 0)},
        "n_hits": int(len(hits)),
        "replication_rate": (float((hits["replication_p"] < 0.05).mean())
                             if len(hits) else 0.0),
        "surface_available": surface is not None,
        "tiers": genes["tier"].value_counts().to_dict() if len(genes) else {},
        "detection_specific_hits": int(det["hit"].sum()),
    }
    write_json_atomic(out / "summary.json", summary)
    (out / "REPORT.md").write_text(
        render_report(summary, counts_df, results["G-trait"], controls, genes, det))
    return summary
