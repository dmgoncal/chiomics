"""Glyco data and feature construction for the Chapter 8 experiments.

Glycopeptide rows in the CPTAC PDAC table are named ``PEPTIDE-N{a}H{b}F{c}S{d}G{e}``
(HexNAc, Hex, Fuc, NeuAc, NeuGc counts). Values are per-sample median-centred log2
ratios against a common reference; they are **not** normalised to the parent
protein, so gene-level glyco still carries protein abundance (quantified in E0).

Representations:

* **G-raw**   gene-level mean of observed glycopeptides (sample-wise, no fitting).
* **G-resid** G-raw minus a per-gene linear fit on parent-protein abundance
  (:class:`ProteinResidualizer`, fit on the training fold only).
* **G-site**  within-site-centred glycoform values: each glycopeptide minus the
  mean of the observed glycoforms on the same peptide backbone in that sample
  (sample-wise; cancels site abundance, i.e. protein level and occupancy).
* **G-trait** mean G-site value over glycoforms of a glycan class, globally or
  per gene (sample-wise).

Everything sample-wise needs no fold handling; anything fitted takes training
rows explicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from chiomics.common.constants import CPTAC_DIR

COMPOSITION_RE = re.compile(r"^N(\d+)H(\d+)F(\d+)S(\d+)G(\d+)$")
GLYCO_META_COLS = ("Sequence", "Gene", "peptide")

# Non-exclusive glycan classes, defined on composition only (no linkage info).
TRAIT_CLASSES = (
    "high_mannose",      # HexNAc2 Hex>=5, no Fuc/Sia
    "paucimannose",      # HexNAc<=2 Hex<=4, no Sia
    "complex_neutral",   # HexNAc>=3, no Fuc, no Sia
    "fucosylated",       # Fuc>=1
    "sialylated",        # NeuAc+NeuGc>=1
    "sialofucosylated",  # Fuc>=1 and Sia>=1
    "highly_branched",   # HexNAc>=5 (tri-/tetra-antennary proxy)
)


# ---------------------------------------------------------------------------
# Parsing and glycan classes
# ---------------------------------------------------------------------------

def parse_glycopeptide_id(seq: str) -> Dict[str, object]:
    """Split ``PEPTIDE-N4H5F1S1G0`` into backbone and composition counts."""
    peptide, _, comp = str(seq).rpartition("-")
    m = COMPOSITION_RE.match(comp)
    if not peptide or m is None:
        raise ValueError(f"Unrecognised glycopeptide id: {seq!r}")
    n, h, f, s, g = (int(x) for x in m.groups())
    return {"peptide": peptide, "composition": comp,
            "N": n, "H": h, "F": f, "S": s, "G": g}


def glycan_classes(n: int, h: int, f: int, s: int, g: int) -> Dict[str, bool]:
    sia = s + g
    return {
        "high_mannose": n == 2 and h >= 5 and f == 0 and sia == 0,
        "paucimannose": n <= 2 and h <= 4 and sia == 0,
        "complex_neutral": n >= 3 and f == 0 and sia == 0,
        "fucosylated": f >= 1,
        "sialylated": sia >= 1,
        "sialofucosylated": f >= 1 and sia >= 1,
        "highly_branched": n >= 5,
    }


def glycopeptide_meta(ids: Sequence[str], genes: Sequence[str]) -> pd.DataFrame:
    rows = []
    for seq, gene in zip(ids, genes):
        rec = parse_glycopeptide_id(seq)
        rec.update(glycan_classes(rec["N"], rec["H"], rec["F"], rec["S"], rec["G"]))
        rec["gene"] = str(gene)
        rec["id"] = str(seq)
        rows.append(rec)
    return pd.DataFrame(rows).set_index("id")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class GlycoTable:
    values: pd.DataFrame   # samples x glycopeptides (log2 ratios, NaN = not observed)
    meta: pd.DataFrame     # glycopeptide id -> peptide, composition, counts, classes, gene


def load_pdac_glyco(tissue: str = "tumor", data_dir: str = CPTAC_DIR) -> GlycoTable:
    path = f"{data_dir}/pdac_glycoprotein_{tissue}.tsv"
    raw = pd.read_csv(path, sep="\t")
    sample_cols = [c for c in raw.columns if c not in GLYCO_META_COLS]
    vals = raw[sample_cols].apply(pd.to_numeric, errors="coerce")
    vals.index = raw["Sequence"].astype(str).values
    meta = glycopeptide_meta(raw["Sequence"].astype(str), raw["Gene"].astype(str))
    return GlycoTable(values=vals.T, meta=meta)


def load_pdac_omic(name: str, data_dir: str = CPTAC_DIR) -> pd.DataFrame:
    """Samples x features for one PDAC context omic (``rnaseq_tumor``, ``scnv`` ...)."""
    df = pd.read_csv(f"{data_dir}/pdac_{name}.tsv", sep="\t", index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[~df.index.duplicated(keep="first")]
    return df.T


def load_pdac_clinical(data_dir: str = CPTAC_DIR) -> pd.DataFrame:
    return pd.read_csv(f"{data_dir}/pdac_clinical.tsv", sep="\t").set_index("case_id")


def pdac_outcomes(clin: pd.DataFrame) -> pd.DataFrame:
    """Harmonised aggressiveness outcomes (NaN where unknown)."""
    out = pd.DataFrame(index=clin.index)
    vs = clin["vital_status"].map({"Deceased": 1.0, "Living": 0.0})
    out["os_event"] = vs
    out["os_time_days"] = pd.to_numeric(clin["follow_up_days"], errors="coerce")
    out["pN_positive"] = clin["pathologic_staging_regional_lymph_nodes_pn"].map(
        {"pN0": 0.0, "pN1": 1.0, "pN2": 1.0})
    out["lvi_present"] = clin["lymph_vascular_invasion"].map(
        {"Present": 1.0, "Not identified": 0.0})
    out["pni_present"] = clin["perineural_invasion"].map(
        {"Present": 1.0, "Not identified": 0.0})
    stage = clin["tumor_stage_pathological"].astype(str)
    out["stage_III_IV"] = np.where(
        stage.str.contains("III|IV"), 1.0,
        np.where(stage.str.contains("Stage I"), 0.0, np.nan))
    return out


def filter_glycopeptides(table: GlycoTable, min_coverage: float) -> GlycoTable:
    """Drop glycopeptides observed in fewer than ``min_coverage`` of samples.

    Sparse rows in the PDAC table carry implausible values (|median| up to ~16 log2)
    and would contaminate gene means and within-site centering. Uses missingness
    only (no values, no labels).
    """
    keep = table.values.columns[table.values.notna().mean(axis=0) >= min_coverage]
    return GlycoTable(values=table.values[keep], meta=table.meta.loc[keep])


# ---------------------------------------------------------------------------
# Sample-wise representations
# ---------------------------------------------------------------------------

def gene_level(table: GlycoTable) -> pd.DataFrame:
    """G-raw: mean of observed glycopeptides per gene (samples x genes)."""
    genes = table.meta.loc[table.values.columns, "gene"].values
    return table.values.T.groupby(genes).mean().T


def within_site_centered(table: GlycoTable, min_forms: int = 2) -> pd.DataFrame:
    """G-site: value minus the mean of observed glycoforms on the same backbone.

    Cells whose backbone has fewer than ``min_forms`` observed glycoforms in that
    sample become NaN (centering would be degenerate).
    """
    v = table.values
    peptides = table.meta.loc[v.columns, "peptide"].values
    grouped = v.T.groupby(peptides)
    site_mean = grouped.transform("mean").T
    site_n = grouped.transform("count").T
    centered = v - site_mean
    return centered.where(site_n >= min_forms)


def trait_scores_global(site_centered: pd.DataFrame, meta: pd.DataFrame,
                        min_obs: int = 20) -> pd.DataFrame:
    """Per-sample mean within-site-centred value over each glycan class."""
    m = meta.loc[site_centered.columns]
    out = {}
    for cls in TRAIT_CLASSES:
        cols = m.index[m[cls].values]
        sub = site_centered[cols]
        score = sub.mean(axis=1)
        out[cls] = score.where(sub.notna().sum(axis=1) >= min_obs)
    return pd.DataFrame(out)


def trait_scores_gene(site_centered: pd.DataFrame, meta: pd.DataFrame,
                      min_obs: int = 2) -> pd.DataFrame:
    """Per-sample, per-(gene, class) mean within-site-centred value."""
    m = meta.loc[site_centered.columns]
    frames = {}
    for cls in TRAIT_CLASSES:
        cols = m.index[m[cls].values]
        if len(cols) == 0:
            continue
        sub = site_centered[cols]
        genes = m.loc[cols, "gene"].values
        mean = sub.T.groupby(genes).mean().T
        count = sub.notna().T.groupby(genes).sum().T
        mean = mean.where(count >= min_obs)
        mean.columns = [f"{g}|{cls}" for g in mean.columns]
        frames[cls] = mean
    return pd.concat(frames.values(), axis=1)


def coverage_filter(df: pd.DataFrame, min_frac: float) -> pd.DataFrame:
    """Keep columns observed in at least ``min_frac`` of rows."""
    return df.loc[:, df.notna().mean(axis=0) >= min_frac]


# ---------------------------------------------------------------------------
# Fitted transforms (fold-safe)
# ---------------------------------------------------------------------------

class ProteinResidualizer:
    """G-resid: per gene, ``glyco - (a + b * protein)`` with (a, b) fit on train rows.

    Genes with fewer than ``min_pairs`` jointly observed training samples, or no
    parent protein, are dropped. Test cells with missing protein become NaN.
    """

    def __init__(self, min_pairs: int = 15):
        self.min_pairs = min_pairs
        self.coef_: Dict[str, tuple] = {}

    def fit(self, glyco_gene: pd.DataFrame, protein: pd.DataFrame) -> "ProteinResidualizer":
        self.coef_ = {}
        for gene in glyco_gene.columns:
            if gene not in protein.columns:
                continue
            y = glyco_gene[gene]
            x = protein.loc[glyco_gene.index, gene]
            ok = y.notna() & x.notna()
            if ok.sum() < self.min_pairs:
                continue
            xv, yv = x[ok].values, y[ok].values
            var = xv.var()
            b = 0.0 if var <= 1e-12 else float(((xv - xv.mean()) * (yv - yv.mean())).mean() / var)
            a = float(yv.mean() - b * xv.mean())
            self.coef_[gene] = (a, b)
        return self

    def transform(self, glyco_gene: pd.DataFrame, protein: pd.DataFrame) -> pd.DataFrame:
        genes = [g for g in self.coef_ if g in glyco_gene.columns]
        out = {}
        for g in genes:
            a, b = self.coef_[g]
            out[g] = glyco_gene[g] - (a + b * protein.loc[glyco_gene.index, g])
        return pd.DataFrame(out, index=glyco_gene.index)


def _svd(x: np.ndarray):
    """Thin SVD; falls back to LAPACK ``gesvd`` when ``gesdd`` fails to converge.

    ``gesdd`` (numpy's default) occasionally reports non-convergence on benign,
    well-conditioned matrices; ``gesvd`` is slower but robust.
    """
    try:
        return np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg

        return scipy.linalg.svd(x, full_matrices=False, lapack_driver="gesvd")


def ridge_gcv_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray,
                      alphas: Sequence[float]) -> tuple:
    """Ridge with intercept; alpha chosen by exact leave-one-out (GCV-style) on train.

    Returns ``(pred_te, alpha)``. Columns of ``x`` are assumed pre-scaled.
    """
    xm = x_tr.mean(axis=0)
    ym = y_tr.mean()
    xc = x_tr - xm
    yc = y_tr - ym
    u, s, vt = _svd(xc)
    uty = u.T @ yc
    s2 = s ** 2
    best = (np.inf, None, None)
    for a in alphas:
        d = s2 / (s2 + a)
        fit = u @ (d * uty)
        h = (u ** 2) @ d + 1.0 / len(y_tr)  # + intercept leverage
        loo = (yc - fit) / np.clip(1.0 - h, 1e-6, None)
        err = float(np.mean(loo ** 2))
        if err < best[0]:
            best = (err, a, d)
    _, a, d = best
    coef = vt.T @ ((s / (s2 + a)) * uty)
    return (x_te - xm) @ coef + ym, float(a)


def make_splits(sample_ids: Sequence[str], strata: Optional[pd.Series],
                seeds: Sequence[int], n_folds: int) -> List[Dict[str, object]]:
    """Repeated stratified K-fold; missing strata form their own stratum."""
    from sklearn.model_selection import StratifiedKFold

    ids = np.asarray(list(sample_ids))
    if strata is None:
        lab = np.zeros(len(ids), dtype=int)
    else:
        lab = strata.reindex(ids).fillna(-1).astype(int).values
    splits = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(ids, lab)):
            splits.append({"seed": int(seed), "fold": fold,
                           "train": ids[tr].tolist(), "test": ids[te].tolist()})
    return splits
