"""E1: how much of PDAC glycosylation is predictable from the other omics?

For every glyco feature in each representation, fit a
ridge regression from context omics and report out-of-fold R² (Q²) over
5 partition seeds × 5 folds. Everything that is fitted (context feature
filtering, imputation, scaling, PCA, protein residualisation, ridge alpha) is
fitted on the training fold only.

Predictor sets
  ctx_all          10 PCs each from rnaseq, protein, phospho, scnv (40 columns)
  ctx_rna          rnaseq PCs only
  ctx_protein      protein PCs only
  parent           the feature's own gene: protein + mRNA (2 columns)
  ctx_all_parent   ctx_all + parent
  ctx_all_perm     ctx_all with training targets permuted (null)

Targets
  G-raw         gene-level glyco (includes protein abundance)
  G-resid       G-raw minus a train-fit parent-protein regression
  G-site        within-site-centred glycoforms (composition at a site)
  G-trait       global glycan-class scores (7)
  G-trait-gene  per (gene, glycan class) scores

Writes ``<out>/e1/{per_feature.csv, summary.json, REPORT.md, splits.json}``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from experiments.common.resume import write_json_atomic
from experiments.glyco import features as gf
from experiments.glyco.e0_characterize import df_to_md, load_config

VARIANTS = ("ctx_all", "ctx_rna", "ctx_protein", "parent", "ctx_all_parent", "ctx_all_perm")
CTX_SHORT = {"rnaseq_tumor": "rna", "protein_tumor": "protein",
             "phosphoproteomics_tumor": "phospho", "scnv": "scnv"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_inputs(cfg: Dict) -> Dict:
    shared, c0, c1 = cfg["shared"], cfg["e0"], cfg["e1"]
    table = gf.filter_glycopeptides(gf.load_pdac_glyco(shared["tissue"]),
                                    c0["glycopeptide_min_coverage"])
    context = {CTX_SHORT[m]: gf.load_pdac_omic(m) for m in shared["context_modalities"]}
    samples = table.values.index
    for df in context.values():
        samples = samples.intersection(df.index)
    samples = pd.Index(sorted(samples))
    context = {k: v.loc[samples] for k, v in context.items()}
    table = gf.GlycoTable(values=table.values.loc[samples], meta=table.meta)

    g_raw = gf.coverage_filter(gf.gene_level(table), c1["target_min_coverage"])
    site = gf.within_site_centered(table, c0["site_min_forms"])
    g_site = gf.coverage_filter(site, c1["glyco_site_min_coverage"])
    trait = gf.trait_scores_global(site, table.meta, c0["trait_global_min_obs"])
    trait_gene = gf.coverage_filter(
        gf.trait_scores_gene(site, table.meta, c0["trait_gene_min_obs"]),
        c1["target_min_coverage"])
    gene_of = {
        "G-raw": {c: c for c in g_raw.columns},
        "G-resid": {c: c for c in g_raw.columns},
        "G-site": table.meta.loc[g_site.columns, "gene"].to_dict(),
        "G-trait": {},
        "G-trait-gene": {c: c.split("|")[0] for c in trait_gene.columns},
    }
    outcomes = gf.pdac_outcomes(gf.load_pdac_clinical()).reindex(samples)
    return {"samples": samples, "context": context, "g_raw": g_raw,
            "targets": {"G-raw": g_raw, "G-site": g_site, "G-trait": trait,
                        "G-trait-gene": trait_gene},
            "gene_of": gene_of, "outcomes": outcomes}


# ---------------------------------------------------------------------------
# Fold-safe context features
# ---------------------------------------------------------------------------

def context_pcs(df: pd.DataFrame, tr: pd.Index, te: pd.Index, c1: Dict,
                seed: int, n_pcs: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    xtr = df.loc[tr].to_numpy(dtype=float)
    xte = df.loc[te].to_numpy(dtype=float)
    keep = np.isnan(xtr).mean(axis=0) <= c1["context_feature_max_missing"]
    xtr, xte = xtr[:, keep], xte[:, keep]
    med = np.nanmedian(xtr, axis=0)
    xtr = np.where(np.isnan(xtr), med, xtr)
    xte = np.where(np.isnan(xte), med, xte)
    var = xtr.var(axis=0, ddof=1)
    top = np.argsort(-var, kind="stable")[: c1["context_top_var_features"]]
    top = top[var[top] > 1e-12]
    xtr, xte = xtr[:, top], xte[:, top]
    mu, sd = xtr.mean(0), xtr.std(0)
    sd[sd < 1e-12] = 1.0
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    k = c1["n_pcs_per_modality"] if n_pcs is None else n_pcs
    pca = PCA(n_components=k, random_state=seed).fit(xtr)
    ptr, pte = pca.transform(xtr), pca.transform(xte)
    s = ptr.std(0)
    s[s < 1e-12] = 1.0
    return ptr / s, pte / s


def parent_features(gene: str, context: Dict[str, pd.DataFrame], tr: pd.Index,
                    te: pd.Index) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    cols_tr, cols_te = [], []
    for mod in ("protein", "rna"):
        df = context[mod]
        if gene not in df.columns:
            continue
        a, b = df.loc[tr, gene], df.loc[te, gene]
        if a.notna().sum() < 10 or a.std() < 1e-12:
            continue
        med = a.median()
        a, b = a.fillna(med).values, b.fillna(med).values
        mu, sd = a.mean(), a.std()
        cols_tr.append((a - mu) / sd)
        cols_te.append((b - mu) / sd)
    if not cols_tr:
        return None
    return np.column_stack(cols_tr), np.column_stack(cols_te)


# ---------------------------------------------------------------------------
# One split
# ---------------------------------------------------------------------------

def run_split(split: Dict, data: Dict, cfg: Dict) -> pd.DataFrame:
    c1 = cfg["e1"]
    alphas = c1["ridge_alphas"]
    tr, te = pd.Index(split["train"]), pd.Index(split["test"])
    rng = np.random.default_rng(10_000 * split["seed"] + split["fold"])

    pcs = {m: context_pcs(df, tr, te, c1, split["seed"]) for m, df in data["context"].items()}
    blocks = {
        "ctx_all": (np.hstack([pcs[m][0] for m in pcs]), np.hstack([pcs[m][1] for m in pcs])),
        "ctx_rna": pcs["rna"],
        "ctx_protein": pcs["protein"],
    }

    resid = gf.ProteinResidualizer(c1["residualizer_min_pairs"]).fit(
        data["g_raw"].loc[tr], data["context"]["protein"].loc[tr])
    targets = dict(data["targets"])
    targets["G-resid"] = resid.transform(data["g_raw"], data["context"]["protein"])

    parent_cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray]]] = {}
    rows = []
    for tname, tdf in targets.items():
        ytr_all, yte_all = tdf.loc[tr], tdf.loc[te]
        for feat in tdf.columns:
            ytr, yte = ytr_all[feat].values, yte_all[feat].values
            mtr, mte = ~np.isnan(ytr), ~np.isnan(yte)
            if mtr.sum() < 20 or mte.sum() == 0:
                continue
            gene = data["gene_of"].get(tname, {}).get(feat)
            par = None
            if gene is not None:
                if gene not in parent_cache:
                    parent_cache[gene] = parent_features(gene, data["context"], tr, te)
                par = parent_cache[gene]
            yperm = ytr[mtr].copy()
            rng.shuffle(yperm)
            for var in VARIANTS:
                if var in ("parent", "ctx_all_parent") and par is None:
                    continue
                if var == "parent":
                    xtr, xte = par
                elif var == "ctx_all_parent":
                    xtr = np.hstack([blocks["ctx_all"][0], par[0]])
                    xte = np.hstack([blocks["ctx_all"][1], par[1]])
                elif var == "ctx_all_perm":
                    xtr, xte = blocks["ctx_all"]
                else:
                    xtr, xte = blocks[var]
                y_fit = yperm if var == "ctx_all_perm" else ytr[mtr]
                pred, _ = gf.ridge_gcv_predict(xtr[mtr], y_fit, xte[mte], alphas)
                rows.append((tname, feat, var, split["seed"], split["fold"],
                             yte[mte], pred))
    out = pd.DataFrame(rows, columns=["target", "feature", "variant", "seed", "fold",
                                      "y", "pred"])
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def oof_r2(group: pd.DataFrame) -> float:
    y = np.concatenate(group["y"].values)
    p = np.concatenate(group["pred"].values)
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 1e-12 or len(y) < 10:
        return np.nan
    return 1.0 - float(((y - p) ** 2).sum()) / sst


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    per_seed = (raw.groupby(["target", "feature", "variant", "seed"])
                .apply(oof_r2, include_groups=False).rename("r2").reset_index())
    agg = (per_seed.groupby(["target", "feature", "variant"])["r2"]
           .agg(r2_mean="mean", r2_sd="std", n_seeds="count").reset_index())
    return agg


def summarise(agg: pd.DataFrame, cfg: Dict) -> Dict:
    c1 = cfg["e1"]
    out: Dict[str, Dict] = {}
    for tname, tdf in agg.groupby("target"):
        null = tdf.loc[tdf.variant == "ctx_all_perm", "r2_mean"].dropna()
        thr = float(null.quantile(c1["null_quantile"])) if len(null) >= 5 else np.nan
        rows = {}
        for var, vdf in tdf.groupby("variant"):
            r = vdf["r2_mean"].dropna()
            rows[var] = {
                "n_features": int(len(r)),
                "median": float(r.median()), "q75": float(r.quantile(.75)),
                "q90": float(r.quantile(.9)), "max": float(r.max()),
                "frac_ge_predictable": float((r >= c1["predictable_r2"]).mean()),
                "frac_gt_null95": float((r > thr).mean()) if np.isfinite(thr) else np.nan,
            }
        out[tname] = {"null95": thr, "variants": rows}
    return out


def render_report(summary: Dict, agg: pd.DataFrame, cfg: Dict, n: int) -> str:
    c1 = cfg["e1"]
    lines = ["# E1: redundancy diagnostic (how predictable is glyco from the other omics?)", "",
             f"Protocol `{cfg['protocol']}`; n={n} PDAC tumours; "
             f"{len(cfg['shared']['partition_seeds'])} seeds × {cfg['shared']['n_folds']} folds "
             "(stratified on OS event). Ridge on fold-safe context PCs; out-of-fold R² per "
             "feature and seed, averaged over seeds.", "",
             f"`predictable` = mean R² ≥ {c1['predictable_r2']}; `> null95` = above the 95th "
             "percentile of the permuted-target R² distribution for that representation.", ""]
    order = ["G-raw", "G-resid", "G-site", "G-trait-gene", "G-trait"]
    for t in order:
        if t not in summary:
            continue
        s = summary[t]
        lines += [f"## {t}", "", f"null95 = {s['null95']:.3f}", "",
                  "| variant | features | median R² | q75 | q90 | max | predictable | > null95 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for var in VARIANTS:
            if var not in s["variants"]:
                continue
            v = s["variants"][var]
            lines.append(f"| {var} | {v['n_features']} | {v['median']:.3f} | {v['q75']:.3f} | "
                         f"{v['q90']:.3f} | {v['max']:.3f} | {v['frac_ge_predictable']:.1%} | "
                         f"{v['frac_gt_null95']:.1%} |")
        lines.append("")
    g = agg[agg.target == "G-trait"].pivot(index="feature", columns="variant", values="r2_mean")
    if not g.empty:
        lines += ["## Global trait scores, per class (mean R²)", "",
                  df_to_md(g[[v for v in VARIANTS if v in g.columns]].round(3)), ""]
    return "\n".join(lines)


def run(out_root: Path, n_jobs: int = -1, limit_features: Optional[int] = None) -> Dict:
    cfg = load_config()
    out = out_root / "e1"
    out.mkdir(parents=True, exist_ok=True)
    data = build_inputs(cfg)
    if limit_features:
        data["targets"] = {k: v.iloc[:, :limit_features] for k, v in data["targets"].items()}
        data["g_raw"] = data["g_raw"].iloc[:, :limit_features]
    shared = cfg["shared"]
    splits = gf.make_splits(data["samples"], data["outcomes"][shared["split_strata"]],
                            shared["partition_seeds"], shared["n_folds"])
    write_json_atomic(out_root / "splits.json", {"protocol": cfg["protocol"], "splits": splits})

    parts: List[pd.DataFrame] = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_split)(s, data, cfg) for s in splits)
    raw = pd.concat(parts, ignore_index=True)
    agg = aggregate(raw)
    agg.to_csv(out / "per_feature.csv", index=False)
    summary = summarise(agg, cfg)
    write_json_atomic(out / "summary.json", {"protocol": cfg["protocol"],
                                             "n_samples": len(data["samples"]),
                                             "results": summary})
    (out / "REPORT.md").write_text(render_report(summary, agg, cfg, len(data["samples"])))
    return summary
