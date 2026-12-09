"""E2: does glyco add to the fused multi-omics context for PDAC aggressiveness?

Pre-registered in ``frozen_config.json["e2"]``.

Part A, augmentation. For every split in ``splits.json`` (5 seeds × 5 folds) and
endpoint (OS primary; pN+, LVI secondary), fit low-capacity penalised heads on
input arms built from fold-safe blocks:

  Z        context representation (``pca``: 10 PCs each of rna/protein/phospho/scnv)
  C        clinical covariates (age, stage III–IV)
  R        a glyco representation (G-trait: 7 scores; high-dimensional ones
           compressed to 10 fold-safe PCs)
  R_perm   R with rows permuted within train and within test (null)
  P[R]     capacity-matched protein control: protein PCs 11.. beyond those in Z

Arms: C, Z, C+Z, C+Z+G-trait, and per R: R, Z+R, Z+R_perm, Z+P[R].
Heads: ridge Cox (λ by inner CV partial likelihood) / ridge logistic (C by
inner CV log-loss). Metrics: fold-level C-index / AUC; contrasts are paired
fold-level differences with Nadeau–Bengio corrected CIs.

Part B, attribution (OS). Ridge Cox on [Z, G] with all G features, per training
fold; |β_G| ranks features. Selection frequency in the top-k across the 25 folds
is compared with a permuted-outcome null; a per-feature Cox score test with a
Z-only offset gives BH q-values. Candidates must pass all three.

Writes ``<out>/e2/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score

from experiments.common.resume import write_json_atomic
from experiments.glyco import features as gf
from experiments.glyco import survival as sv
from experiments.glyco.e0_characterize import load_config
from experiments.glyco.e1_redundancy import build_inputs, context_pcs

ENDPOINTS = ("os", "pN_positive", "lvi_present")
HIGHDIM = ("G-trait-gene", "G-site", "G-resid", "G-raw")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_data(cfg: Dict) -> Dict:
    data = build_inputs(cfg)
    clin = gf.load_pdac_clinical().reindex(data["samples"])
    out = data["outcomes"]
    data["clinical"] = pd.DataFrame({
        "age": pd.to_numeric(clin["age"], errors="coerce"),
        "stage_III_IV": out["stage_III_IV"],
    })
    t, e = out["os_time_days"], out["os_event"]
    data["os_ok"] = (t.notna() & e.notna() & (t > 0)).values
    return data


def endpoint_rows(data: Dict, endpoint: str, ids: pd.Index) -> np.ndarray:
    pos = data["samples"].get_indexer(ids)
    if endpoint == "os":
        return data["os_ok"][pos]
    return data["outcomes"][endpoint].notna().values[pos]


def endpoint_y(data: Dict, endpoint: str, ids: pd.Index):
    o = data["outcomes"].loc[ids]
    if endpoint == "os":
        return o["os_time_days"].values.astype(float), o["os_event"].values.astype(int)
    return o[endpoint].values.astype(int)


# ---------------------------------------------------------------------------
# Fold-safe blocks
# ---------------------------------------------------------------------------

def _impute_std(xtr: np.ndarray, xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    xtr = np.where(np.isnan(xtr), mu, xtr)
    xte = np.where(np.isnan(xte), mu, xte)
    m, s = xtr.mean(0), xtr.std(0)
    s[s < 1e-12] = 1.0
    return (xtr - m) / s, (xte - m) / s


def _pcs(xtr: np.ndarray, xte: np.ndarray, k: int, seed: int):
    k = min(k, xtr.shape[0] - 1, xtr.shape[1])
    pca = PCA(n_components=k, random_state=seed).fit(xtr)
    a, b = pca.transform(xtr), pca.transform(xte)
    s = a.std(0)
    s[s < 1e-12] = 1.0
    return a / s, b / s


def glyco_targets(data: Dict, tr: pd.Index, cfg: Dict) -> Dict[str, pd.DataFrame]:
    t = dict(data["targets"])
    resid = gf.ProteinResidualizer(cfg["e1"]["residualizer_min_pairs"]).fit(
        data["g_raw"].loc[tr], data["context"]["protein"].loc[tr])
    t["G-resid"] = resid.transform(data["g_raw"], data["context"]["protein"])
    return t


def build_blocks(split: Dict, data: Dict, cfg: Dict) -> Dict[str, Tuple]:
    c1, c2 = cfg["e1"], cfg["e2"]
    tr, te = pd.Index(split["train"]), pd.Index(split["test"])
    seed = split["seed"]
    rng = np.random.default_rng(1_000 * seed + split["fold"])
    if data.get("z_blocks") is not None:  # E4: frozen-XVAE latent as the context
        z_block = data["z_blocks"][(seed, split["fold"])]
    else:
        pcs = {m: context_pcs(df, tr, te, c1, seed) for m, df in data["context"].items()}
        z_block = (np.hstack([pcs[m][0] for m in pcs]),
                   np.hstack([pcs[m][1] for m in pcs]))
    blocks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"Z": z_block}
    c = data["clinical"]
    blocks["C"] = _impute_std(c.loc[tr].values.astype(float), c.loc[te].values.astype(float))
    for endpoint, cols in c2.get("clinical_covariates_by_endpoint", {}).items():
        ce = c[cols]  # per-endpoint clinical model
        blocks[f"C@{endpoint}"] = _impute_std(ce.loc[tr].values.astype(float),
                                              ce.loc[te].values.astype(float))

    n_base = c1["n_pcs_per_modality"]
    n_extra = max(c2["protein_control_pcs_beyond_context"], c2["highdim_glyco_pcs"])
    ptr, pte = context_pcs(data["context"]["protein"], tr, te, c1, seed,
                           n_pcs=n_base + n_extra)
    targets = glyco_targets(data, tr, cfg)
    for rep in c2["glyco_representations"]:
        g = targets[rep]
        gtr, gte = _impute_std(g.loc[tr].values.astype(float), g.loc[te].values.astype(float))
        if rep in HIGHDIM:
            gtr, gte = _pcs(gtr, gte, c2["highdim_glyco_pcs"], seed)
        k = gtr.shape[1]
        blocks[rep] = (gtr, gte)
        blocks[f"{rep}_perm"] = (gtr[rng.permutation(len(gtr))], gte[rng.permutation(len(gte))])
        blocks[f"P[{rep}]"] = (ptr[:, n_base:n_base + k], pte[:, n_base:n_base + k])
    return blocks


def arm_list(cfg: Dict) -> Dict[str, List[str]]:
    primary = cfg["e2"]["primary_glyco"]
    arms = {"C": ["C"], "Z": ["Z"], "C+Z": ["C", "Z"],
            f"C+Z+{primary}": ["C", "Z", primary]}
    for rep in cfg["e2"]["glyco_representations"]:
        arms[rep] = [rep]
        arms[f"Z+{rep}"] = ["Z", rep]
        arms[f"Z+{rep}_perm"] = ["Z", f"{rep}_perm"]
        arms[f"Z+P[{rep}]"] = ["Z", f"P[{rep}]"]
    return arms


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------

def fit_predict(endpoint: str, xtr, ytr, xte, cfg: Dict, seed: int) -> np.ndarray:
    c2 = cfg["e2"]
    if endpoint == "os":
        ttr, etr = ytr
        lam = sv.select_lambda_cvpl(xtr, ttr, etr, c2["cox_lambdas"],
                                    c2["inner_folds"], seed)
        return sv.RidgeCox(lam).fit(xtr, ttr, etr).predict(xte)
    if len(np.unique(ytr)) < 2:
        return np.full(len(xte), float(np.mean(ytr)))
    clf = LogisticRegressionCV(Cs=c2["logistic_Cs"], cv=c2["inner_folds"],
                               scoring="neg_log_loss", max_iter=5000,
                               random_state=seed).fit(xtr, ytr)
    return clf.predict_proba(xte)[:, 1]


def metric(endpoint: str, y, pred) -> float:
    if endpoint == "os":
        t, e = y
        return sv.harrell_c(t, e, pred)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, pred))


def clinical_block(name: str, endpoint: str, blocks: Dict) -> str:
    """Use the endpoint's own clinical block when the config defines one."""
    if name == "C" and f"C@{endpoint}" in blocks:
        return f"C@{endpoint}"
    return name


def run_split_aug(split: Dict, data: Dict, cfg: Dict) -> List[Dict]:
    tr, te = pd.Index(split["train"]), pd.Index(split["test"])
    blocks = build_blocks(split, data, cfg)
    rows = []
    for endpoint in ENDPOINTS:
        mtr, mte = endpoint_rows(data, endpoint, tr), endpoint_rows(data, endpoint, te)
        ytr, yte = endpoint_y(data, endpoint, tr[mtr]), endpoint_y(data, endpoint, te[mte])
        for arm, parts in arm_list(cfg).items():
            parts = [clinical_block(b, endpoint, blocks) for b in parts]
            xtr = np.hstack([blocks[b][0] for b in parts])[mtr]
            xte = np.hstack([blocks[b][1] for b in parts])[mte]
            pred = fit_predict(endpoint, xtr, ytr, xte, cfg, split["seed"])
            rows.append({"endpoint": endpoint, "arm": arm, "seed": split["seed"],
                         "fold": split["fold"], "n_train": int(mtr.sum()),
                         "n_test": int(mte.sum()), "metric": metric(endpoint, yte, pred),
                         "ids": te[mte].tolist(), "pred": pred})
    return rows


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------

def run_split_attr(split: Dict, data: Dict, cfg: Dict) -> List[Dict]:
    c1, c2 = cfg["e1"], cfg["e2"]
    a = c2["attribution"]
    tr = pd.Index(split["train"])
    tr = tr[endpoint_rows(data, "os", tr)]
    ttr, etr = endpoint_y(data, "os", tr)
    seed = split["seed"]
    pcs = [context_pcs(df, tr, tr, c1, seed)[0] for df in data["context"].values()]
    z = np.hstack(pcs)
    targets = glyco_targets(data, tr, cfg)
    out = []
    for rep in a["representations"]:
        # fixed column order across folds (G-resid genes can differ by fold)
        g = targets[rep].reindex(columns=data["attr_cols"][rep]).loc[tr]
        g, _ = _impute_std(g.values.astype(float), g.values.astype(float))
        x = np.hstack([z, g])
        lam = sv.select_lambda_cvpl(x, ttr, etr, c2["cox_lambdas"], c2["inner_folds"], seed)
        beta = sv.RidgeCox(lam).fit(x, ttr, etr).coef_[z.shape[1]:]
        out.append({"rep": rep, "perm": -1, "seed": seed, "fold": split["fold"],
                    "lam": lam, "beta": beta})
        for p in range(a["n_null_permutations"]):
            rng = np.random.default_rng([p, seed, split["fold"]])
            idx = rng.permutation(len(tr))
            bn = sv.RidgeCox(lam).fit(x, ttr[idx], etr[idx]).coef_[z.shape[1]:]
            out.append({"rep": rep, "perm": p, "seed": seed, "fold": split["fold"],
                        "lam": lam, "beta": bn})
    return out


def _topk_freq(betas: np.ndarray, k: int) -> np.ndarray:
    """betas: (n_fits, p) -> fraction of fits where each feature is in the top-k |β|."""
    ranks = np.argsort(-np.abs(betas), axis=1)[:, :k]
    hits = np.zeros(betas.shape[1])
    for r in ranks:
        hits[r] += 1
    return hits / betas.shape[0]


def univariate_scores(data: Dict, cfg: Dict, rep: str) -> pd.DataFrame:
    """Score test per feature on all OS patients, offset = Z-only ridge-Cox risk."""
    c1, c2 = cfg["e1"], cfg["e2"]
    ids = data["samples"][data["os_ok"]]
    t, e = endpoint_y(data, "os", ids)
    z = np.hstack([context_pcs(df, ids, ids, c1, 0)[0] for df in data["context"].values()])
    lam = sv.select_lambda_cvpl(z, t, e, c2["cox_lambdas"], c2["inner_folds"], 0)
    offset = sv.RidgeCox(lam).fit(z, t, e).predict(z)
    targets = glyco_targets(data, ids, cfg)
    g = targets[rep].reindex(columns=data["attr_cols"][rep]).loc[ids]
    x, _ = _impute_std(g.values.astype(float), g.values.astype(float))
    zs, p = sv.cox_score_test(x, t, e, offset=offset)
    return pd.DataFrame({"feature": g.columns, "score_z": zs, "p": p,
                         "q": sv.bh_fdr(p)}).set_index("feature")


def summarise_attribution(attr: List[Dict], data: Dict, cfg: Dict) -> Dict[str, pd.DataFrame]:
    a = cfg["e2"]["attribution"]
    df = pd.DataFrame(attr)
    out = {}
    for rep, rdf in df.groupby("rep"):
        feats = data["attr_cols"][rep]
        real = np.vstack(rdf.loc[rdf.perm == -1].sort_values(["seed", "fold"]).beta.values)
        p = real.shape[1]
        k = min(a["top_k"], max(1, p // 10))
        freq = _topk_freq(real, k)
        null_freqs = []
        for _, pdf in rdf[rdf.perm >= 0].groupby("perm"):
            null_freqs.append(_topk_freq(np.vstack(pdf.sort_values(["seed", "fold"]).beta.values), k))
        null_thr = float(np.quantile(np.concatenate(null_freqs), a["null_quantile"]))
        uni = univariate_scores(data, cfg, rep).reindex(feats)
        tab = pd.DataFrame({
            "selection_freq": freq,
            "mean_beta": real.mean(0),
            "sign_consistency": np.abs(np.sign(real).mean(0)),
        }, index=feats)
        tab = tab.join(uni)
        tab["top_k"] = k
        tab["null_freq_thr"] = null_thr
        tab["candidate"] = ((tab.selection_freq >= a["min_selection_frequency"])
                            & (tab.selection_freq > null_thr)
                            & (tab.q < a["max_fdr"]))
        out[rep] = tab.sort_values(["candidate", "selection_freq", "p"],
                                   ascending=[False, False, True])
    return out


# ---------------------------------------------------------------------------
# Aggregation and report
# ---------------------------------------------------------------------------

def contrasts(fold_df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    primary = cfg["e2"]["primary_glyco"]
    pairs = [("C+Z", "C"), (f"C+Z+{primary}", "C+Z")]
    for rep in cfg["e2"]["glyco_representations"]:
        pairs += [(f"Z+{rep}", "Z"), (f"Z+{rep}", f"Z+P[{rep}]"),
                  (f"Z+{rep}", f"Z+{rep}_perm")]
    rows = []
    for endpoint, edf in fold_df.groupby("endpoint"):
        piv = edf.pivot_table(index=["seed", "fold"], columns="arm", values="metric")
        ntr = edf.n_train.mean()
        nte = edf.n_test.mean()
        for a, b in pairs:
            d = (piv[a] - piv[b]).values
            mean, lo, hi = sv.nadeau_bengio_ci(d, int(ntr), int(nte))
            rows.append({"endpoint": endpoint, "contrast": f"{a} − {b}", "a": a, "b": b,
                         "mean_delta": mean, "ci_lo": lo, "ci_hi": hi,
                         "frac_folds_positive": float(np.mean(d[np.isfinite(d)] > 0))})
    return pd.DataFrame(rows)


def pooled_metrics(rows: List[Dict], data: Dict) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (endpoint, arm, seed), g in df.groupby(["endpoint", "arm", "seed"]):
        ids = pd.Index(np.concatenate(g.ids.values))
        pred = np.concatenate(g.pred.values)
        out.append({"endpoint": endpoint, "arm": arm, "seed": seed,
                    "pooled": metric(endpoint, endpoint_y(data, endpoint, ids), pred)})
    return pd.DataFrame(out)


def gate_verdict(con: pd.DataFrame, cfg: Dict) -> Dict:
    g = cfg["e2"]["gate"]
    primary = cfg["e2"]["primary_glyco"]
    c = con[con.endpoint == "os"].set_index("contrast")
    main = c.loc[f"Z+{primary} − Z"]
    vs_p = c.loc[f"Z+{primary} − Z+P[{primary}]"]
    vs_perm = c.loc[f"Z+{primary} − Z+{primary}_perm"]
    checks = {
        "delta_ge_min": bool(main.mean_delta >= g["min_delta"]),
        "ci_lower_gt_0": bool(main.ci_lo > 0),
        "beats_protein_control": bool(vs_p.mean_delta > 0),
        "beats_permuted": bool(vs_perm.mean_delta > 0),
    }
    return {"contrast": f"Z+{primary} − Z (OS)", "mean_delta": float(main.mean_delta),
            "ci": [float(main.ci_lo), float(main.ci_hi)], "checks": checks,
            "verdict": "PASS" if all(checks.values()) else "FAIL"}


def render_report(cfg, fold_df, pooled, con, gate, attr_tabs, n) -> str:
    lines = ["# E2: glyco augmentation and attribution (PDAC)", "",
             f"Protocol `{cfg['protocol']}`; n={n}; context `Z` = "
             f"{', '.join(cfg['e2']['context_representation'])}; "
             "5 seeds × 5 folds (splits shared with E1).", "",
             f"## Gate: **{gate['verdict']}**", "",
             f"{gate['contrast']}: Δ = {gate['mean_delta']:+.3f} "
             f"(NB 95% CI {gate['ci'][0]:+.3f} to {gate['ci'][1]:+.3f}); "
             f"rule Δ ≥ {cfg['e2']['gate']['min_delta']} and CI > 0, and beats the "
             "protein and permuted controls.", ""]
    lines += [f"- {k}: {'yes' if v else 'no'}" for k, v in gate["checks"].items()]
    for endpoint in ENDPOINTS:
        name = "C-index" if endpoint == "os" else "AUC"
        e = fold_df[fold_df.endpoint == endpoint].groupby("arm").metric.agg(["mean", "std"])
        p = pooled[pooled.endpoint == endpoint].groupby("arm").pooled.mean()
        e = e.join(p.rename("pooled")).sort_values("mean", ascending=False)
        lines += ["", f"## {endpoint}: arms ({name})", "",
                  "| arm | fold mean | fold sd | pooled OOF |", "|---|---:|---:|---:|"]
        lines += [f"| {a} | {r['mean']:.3f} | {r['std']:.3f} | {r['pooled']:.3f} |"
                  for a, r in e.iterrows()]
        cc = con[con.endpoint == endpoint]
        lines += ["", f"### {endpoint}: contrasts (paired, fold level)", "",
                  "| contrast | Δ | 95% CI (NB) | folds > 0 |", "|---|---:|---|---:|"]
        lines += [f"| {r.contrast} | {r.mean_delta:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | "
                  f"{r.frac_folds_positive:.0%} |" for r in cc.itertuples()]
    lines += ["", "## Attribution (OS)", ""]
    for rep, tab in attr_tabs.items():
        n_c = int(tab.candidate.sum())
        lines += [f"### {rep}: {n_c} candidate(s); top-{int(tab.top_k.iloc[0])} null "
                  f"threshold {tab.null_freq_thr.iloc[0]:.2f}; "
                  f"{int((tab.q < cfg['e2']['attribution']['max_fdr']).sum())} features with "
                  f"univariate q < {cfg['e2']['attribution']['max_fdr']}", "",
                  "| feature | sel. freq | sign cons. | mean β | score z | q | candidate |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for f, r in tab.head(15).iterrows():
            lines.append(f"| {f} | {r.selection_freq:.2f} | {r.sign_consistency:.2f} | "
                         f"{r.mean_beta:+.3f} | {r.score_z:+.2f} | {r.q:.3f} | "
                         f"{'yes' if r.candidate else ''} |")
        lines.append("")
    return "\n".join(lines)


def run(out_root: Path, n_jobs: int = -1, smoke: bool = False,
        z_blocks: Optional[Dict] = None, out_name: str = "e2",
        attribution: bool = True) -> Dict:
    """``z_blocks`` maps (seed, fold) -> (Z_train, Z_test) to replace the PCA context."""
    cfg = load_config()
    out = out_root / out_name
    out.mkdir(parents=True, exist_ok=True)
    data = build_data(cfg)
    data["z_blocks"] = z_blocks
    if z_blocks is not None:
        cfg["e2"]["context_representation"] = ["xvae (frozen pan-CPTAC, 40 PCs)"]
    sh = cfg["shared"]
    splits = gf.make_splits(data["samples"], data["outcomes"][sh["split_strata"]],
                            sh["partition_seeds"], sh["n_folds"])
    full_targets = glyco_targets(data, data["samples"], cfg)
    data["attr_cols"] = {r: full_targets[r].columns for r in full_targets}
    if smoke:
        splits = splits[:2]
        cfg["e2"]["attribution"]["n_null_permutations"] = 2
    aug = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_split_aug)(s, data, cfg) for s in splits)
    rows = [r for part in aug for r in part]
    fold_df = pd.DataFrame(rows).drop(columns=["ids", "pred"])
    fold_df.to_csv(out / "fold_metrics.csv", index=False)
    pooled = pooled_metrics(rows, data)
    pooled.to_csv(out / "pooled_metrics.csv", index=False)
    con = contrasts(fold_df, cfg)
    con.to_csv(out / "contrasts.csv", index=False)
    gate = gate_verdict(con, cfg)

    attr_tabs: Dict[str, pd.DataFrame] = {}
    if attribution:
        attr = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(run_split_attr)(s, data, cfg) for s in splits)
        attr_tabs = summarise_attribution([r for part in attr for r in part], data, cfg)
    for rep, tab in attr_tabs.items():
        tab.to_csv(out / f"attribution_{rep}.csv")
    summary = {"protocol": cfg["protocol"], "n_samples": len(data["samples"]),
               "n_os": int(data["os_ok"].sum()), "gate": gate,
               "candidates": {rep: tab.index[tab.candidate].tolist()
                              for rep, tab in attr_tabs.items()}}
    write_json_atomic(out / "summary.json", summary)
    (out / "REPORT.md").write_text(
        render_report(cfg, fold_df, pooled, con, gate, attr_tabs, len(data["samples"])))
    return summary
