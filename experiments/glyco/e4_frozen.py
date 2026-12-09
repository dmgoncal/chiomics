"""E4: a frozen pan-CPTAC XVAE as glyco context (the "freeze and add arms" idea).

Pre-registered in ``frozen_config.json["e4"]``.

1. **Backbone.** An unsupervised XVAE (R1 base recipe, concat fusion) is trained
   through the framework (``run_deep_fold``) on the tumours of
   nine non-PDAC CPTAC cohorts. ``split_mode=loco`` with ``loco_cohort=pdac``
   keeps PDAC out of training, validation and every preprocessing fit.
2. **Encoding.** For each E1/E2 split, PDAC context omics are harmonised with
   training-fold statistics, passed through the backbone's saved preprocessors
   and encoded with the frozen encoder (posterior mean). The latent is then a
   context block exactly like E1/E2's PCA context.
3. **Reconstruction (glyco arm).** E1's targets predicted from the latent by
   ridge and by a multi-output MLP decoder, paired with the PCA context.
4. **Augmentation.** E2 rerun with ``Z`` = the latent; gate unchanged.

Writes ``<out>/e4/``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor

from experiments.common.resume import write_json_atomic
from experiments.glyco import features as gf
from experiments.glyco.e0_characterize import df_to_md, load_config
from experiments.glyco.e1_redundancy import (
    aggregate,
    build_inputs,
    context_pcs,
)

logger = logging.getLogger(__name__)

PDAC_CTX = {"rnaseq": "rna", "protein": "protein",
            "phosphoproteomics": "phospho", "scnv": "scnv"}
VARIANTS = ("ctx_all", "xvae", "xvae_full", "xvae_mlp", "xvae_perm")
MLP_ALPHAS = (0.1, 1.0, 10.0)


# ---------------------------------------------------------------------------
# Harmonisation
# ---------------------------------------------------------------------------

def harmonize_stats(df: pd.DataFrame) -> Tuple[pd.Series, float]:
    """Per-feature mean and pooled SD of the centred matrix (NaN-aware)."""
    mu = df.mean(axis=0, skipna=True)
    centred = df - mu
    sd = float(np.nanstd(centred.to_numpy(dtype=float)))
    return mu, (sd if np.isfinite(sd) and sd > 1e-12 else 1.0)


def harmonize(df: pd.DataFrame, stats: Tuple[pd.Series, float]) -> pd.DataFrame:
    mu, sd = stats
    return (df - mu.reindex(df.columns)) / sd


def _dedupe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    return df.loc[~df.index.duplicated(keep="first")]


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------

def build_pretraining_data(cfg: Dict) -> Dict:
    """Harmonised pan-CPTAC dict (+ PDAC as the LOCO test cohort)."""
    from chiomics.data.cptac import load_cptac_omic
    from chiomics.data.utils import (
        align_datasets,
        drop_all_nan_omics_samples,
        prefix_sample_index,
    )

    bb = cfg["e4"]["backbone"]
    cohorts = list(bb["cohorts"]) + [bb["held_out"]]
    per_mod: Dict[str, List[pd.DataFrame]] = {m: [] for m in bb["modalities"]}
    labels: List[pd.Series] = []
    counts: Dict[str, Dict[str, int]] = {}
    for idx, cohort in enumerate(cohorts):
        counts[cohort] = {}
        ids = None
        for m in bb["modalities"]:
            try:
                df = _dedupe(load_cptac_omic(cohort, m, tissue=bb["tissue"]))
            except FileNotFoundError:
                continue
            df = harmonize(df, harmonize_stats(df))
            df.index = prefix_sample_index(cohort, idx, df.index)
            per_mod[m].append(df)
            counts[cohort][m] = int(len(df))
            ids = df.index if ids is None else ids.union(df.index)
        labels.append(pd.Series(cohort, index=ids, name="cohort"))
    omics = {m: pd.concat(frames, axis=0, join="outer", sort=False)
             for m, frames in per_mod.items() if frames}
    target = pd.concat(labels)
    target = target[~target.index.duplicated()]
    aligned = align_datasets({**omics, "targets": {"cohort": target}}, how="outer")
    aligned = drop_all_nan_omics_samples(aligned)
    return {"data": aligned, "counts": counts}


def backbone_paths(out_root: Path) -> Dict[str, Path]:
    d = out_root / "e4"
    return {"dir": d, "meta": d / "backbone.json"}


def train_backbone(cfg: Dict, out_root: Path, smoke: bool = False) -> Dict:
    """Train (or reuse) the frozen backbone; returns its metadata."""
    import torch

    from experiments.common.runner import build_deep_args, run_deep_fold

    paths = backbone_paths(out_root)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    stem = "glyco_e4_pancptac_backbone" + ("_smoke" if smoke else "")
    if paths["meta"].is_file() and not smoke:
        meta = json.loads(paths["meta"].read_text())
        if Path(meta["checkpoint"]).is_file():
            return meta

    bb = cfg["e4"]["backbone"]
    r1 = json.loads((Path(__file__).resolve().parents[1] / "ablations"
                     / "frozen_config.json").read_text())
    recipe = {k: v for k, v in r1.items() if k != "notes"}
    recipe.update(bb["overrides"])
    if smoke:
        recipe["epochs"] = 2
    built = build_pretraining_data(cfg)
    data = built["data"]
    layers = list(bb["modalities"])
    torch.set_num_threads(6)
    args = build_deep_args(
        projects=list(bb["cohorts"]), layers=layers, outcome="cohort",
        seed=bb["model_seed"], cv_splits=1, task_type="multiclass",
        output_dim=len(bb["cohorts"]) + 1,
        split_mode="loco", loco_cohort=bb["held_out"],
        cv_val_ratio=bb["cv_val_ratio"], checkpoint_stem=stem, **recipe)
    result = run_deep_fold(args, dict(data), 0, torch.device("cpu"),
                           unique_run_id=stem) or {}
    keep = {k: v for k, v in result.items()
            if isinstance(v, (int, float, str)) and not isinstance(v, bool)}
    meta = {"checkpoint": result.get("checkpoint_path"), "layers": layers,
            "n_samples": {c: v for c, v in built["counts"].items()},
            "recipe": recipe, "result": keep}
    if not smoke:
        write_json_atomic(paths["meta"], meta)
    return meta


def load_backbone(meta: Dict):
    from chiomics.learning.models import XVAEClassifierWrapper
    from chiomics.learning.utils import load_model, load_preprocessors

    model = load_model(XVAEClassifierWrapper, meta["checkpoint"])
    preps = load_preprocessors(meta["checkpoint"])
    for prep in preps.values():
        if not hasattr(prep, "sample_median_center"):
            prep.sample_median_center = False
    return model, preps


def encode(model, preps: Dict, frames: Dict[str, pd.DataFrame],
           layers: List[str]) -> np.ndarray:
    """Frozen-encoder posterior mean for already-harmonised frames."""
    import torch

    xs, pres = [], []
    for m in layers:
        t = preps[m].transform(frames[m])
        pres.append(t.notna().any(axis=1).to_numpy())
        xs.append(torch.tensor(t.fillna(0.0).to_numpy(), dtype=torch.float32))
    mp = torch.tensor(np.stack(pres, axis=1), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        z = model.encode(xs, modality_presence=mp, feature_masks=None)
    if isinstance(z, tuple):
        z = z[0]
    return z.cpu().numpy().astype(float)


def feature_overlap(preps: Dict, frames: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """Fraction of each modality's selected backbone features observed in PDAC."""
    out = {}
    for m, p in preps.items():
        names = list(p._feature_names)
        cols = frames[m].columns.intersection(names)
        obs = (frames[m][cols].notna().mean(axis=0) if len(cols)
               else pd.Series(dtype=float))
        out[m] = float(obs.sum() / max(len(names), 1))
    return out


def pdac_latents(meta: Dict, samples: pd.Index, splits: List[Dict],
                 cfg: Dict) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    """Per split: (z_train, z_test) with training-fold harmonisation."""
    from chiomics.data.cptac import load_cptac_omic

    model, preps = load_backbone(meta)
    layers = meta["layers"]
    raw = {m: _dedupe(load_cptac_omic("pdac", m, tissue="tumor")).reindex(samples)
           for m in layers}
    out = {}
    for s in splits:
        tr, te = pd.Index(s["train"]), pd.Index(s["test"])
        frames_tr, frames_te = {}, {}
        for m in layers:
            st = harmonize_stats(raw[m].loc[tr])
            frames_tr[m] = harmonize(raw[m].loc[tr], st)
            frames_te[m] = harmonize(raw[m].loc[te], st)
        out[(s["seed"], s["fold"])] = (encode(model, preps, frames_tr, layers),
                                       encode(model, preps, frames_te, layers))
    full = {m: harmonize(raw[m], harmonize_stats(raw[m])) for m in layers}
    meta["pdac_feature_overlap"] = feature_overlap(preps, full)
    return out


def latent_blocks(ztr: np.ndarray, zte: np.ndarray, n_pcs: int, seed: int):
    """(primary 40-PC block, full standardised block), both fold-safe."""
    mu, sd = ztr.mean(0), ztr.std(0)
    sd[sd < 1e-12] = 1.0
    ftr, fte = (ztr - mu) / sd, (zte - mu) / sd
    k = min(n_pcs, ftr.shape[1], ftr.shape[0] - 1)
    pca = PCA(n_components=k, random_state=seed).fit(ftr)
    ptr, pte = pca.transform(ftr), pca.transform(fte)
    s = ptr.std(0)
    s[s < 1e-12] = 1.0
    return (ptr / s, pte / s), (ftr, fte)


# ---------------------------------------------------------------------------
# Reconstruction (E1 with the latent)
# ---------------------------------------------------------------------------

def mlp_decoder(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray,
                seed: int) -> np.ndarray:
    """Multi-output MLP decoder; alpha by inner 3-fold CV mean R^2.

    ``ytr`` may hold NaN: training targets are mean-imputed and standardised.
    Returns predictions on the original target scale.
    """
    mu = np.nanmean(ytr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    y = np.where(np.isnan(ytr), mu, ytr)
    sd = y.std(0)
    sd[sd < 1e-12] = 1.0
    ys = (y - mu) / sd

    def fit(alpha, xa, ya):
        return MLPRegressor(hidden_layer_sizes=(128,), activation="tanh",
                            alpha=alpha, early_stopping=True,
                            validation_fraction=0.2, max_iter=2000,
                            random_state=seed).fit(xa, ya)

    best, best_score = MLP_ALPHAS[0], -np.inf
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    for alpha in MLP_ALPHAS:
        sse = sst = 0.0
        for a, b in kf.split(xtr):
            pred = fit(alpha, xtr[a], ys[a]).predict(xtr[b]).reshape(len(b), -1)
            obs = ~np.isnan(ytr[b])
            sse += float(((ys[b] - pred) ** 2)[obs].sum())
            sst += float(((ys[b] - ys[a].mean(0)) ** 2)[obs].sum())
        score = 1.0 - sse / sst if sst > 0 else -np.inf
        if score > best_score:
            best, best_score = alpha, score
    pred = fit(best, xtr, ys).predict(xte).reshape(len(xte), -1)
    return pred * sd + mu


def run_split_recon(split: Dict, data: Dict, cfg: Dict, z: Tuple) -> pd.DataFrame:
    c1 = cfg["e1"]
    alphas = c1["ridge_alphas"]
    n_pcs = len(data["context"]) * c1["n_pcs_per_modality"]
    tr, te = pd.Index(split["train"]), pd.Index(split["test"])
    seed = split["seed"]
    rng = np.random.default_rng(20_000 * seed + split["fold"])
    pcs = [context_pcs(df, tr, te, c1, seed) for df in data["context"].values()]
    lat, full = latent_blocks(z[0], z[1], n_pcs, seed)
    blocks = {"ctx_all": (np.hstack([p[0] for p in pcs]), np.hstack([p[1] for p in pcs])),
              "xvae": lat, "xvae_full": full}

    resid = gf.ProteinResidualizer(c1["residualizer_min_pairs"]).fit(
        data["g_raw"].loc[tr], data["context"]["protein"].loc[tr])
    targets = dict(data["targets"])
    targets["G-resid"] = resid.transform(data["g_raw"], data["context"]["protein"])
    want = cfg["e4"]["reconstruction"]["targets"]

    rows = []
    for tname in want:
        tdf = targets[tname]
        ytr_all = tdf.loc[tr].to_numpy(dtype=float)
        yte_all = tdf.loc[te].to_numpy(dtype=float)
        ok = (~np.isnan(ytr_all)).sum(0) >= 20
        mlp_pred = mlp_decoder(lat[0], ytr_all[:, ok], lat[1], seed)
        mlp_col = {j: i for i, j in enumerate(np.where(ok)[0])}
        for j, feat in enumerate(tdf.columns):
            ytr, yte = ytr_all[:, j], yte_all[:, j]
            mtr, mte = ~np.isnan(ytr), ~np.isnan(yte)
            if not ok[j] or mte.sum() == 0:
                continue
            yperm = ytr[mtr].copy()
            rng.shuffle(yperm)
            for var in VARIANTS:
                if var == "xvae_mlp":
                    pred = mlp_pred[mte, mlp_col[j]]
                else:
                    xtr, xte = blocks["xvae" if var == "xvae_perm" else var]
                    y_fit = yperm if var == "xvae_perm" else ytr[mtr]
                    pred, _ = gf.ridge_gcv_predict(xtr[mtr], y_fit, xte[mte], alphas)
                rows.append((tname, feat, var, seed, split["fold"], yte[mte], pred))
    return pd.DataFrame(rows, columns=["target", "feature", "variant", "seed", "fold",
                                       "y", "pred"])


def summarise_recon(agg: pd.DataFrame, cfg: Dict) -> Dict:
    c1 = cfg["e1"]
    out = {}
    for tname, tdf in agg.groupby("target"):
        null = tdf.loc[tdf.variant == "xvae_perm", "r2_mean"].dropna()
        thr = float(null.quantile(c1["null_quantile"])) if len(null) >= 5 else np.nan
        piv = tdf.pivot_table(index="feature", columns="variant", values="r2_mean")
        rows = {}
        for var in VARIANTS:
            if var not in piv:
                continue
            r = piv[var].dropna()
            rows[var] = {"n_features": int(len(r)), "median": float(r.median()),
                         "q90": float(r.quantile(.9)),
                         "frac_ge_predictable": float((r >= c1["predictable_r2"]).mean()),
                         "frac_gt_null95": float((r > thr).mean())
                         if np.isfinite(thr) else np.nan}
        both = piv[["xvae", "ctx_all"]].dropna() if {"xvae", "ctx_all"} <= set(piv) \
            else pd.DataFrame()
        out[tname] = {"null95": thr, "variants": rows,
                      "median_delta_xvae_minus_ctx": float(
                          both["xvae"].median() - both["ctx_all"].median())
                      if len(both) else np.nan,
                      "frac_features_xvae_better": float(
                          (both["xvae"] > both["ctx_all"]).mean()) if len(both) else np.nan}
    return out


def recon_verdict(summary: Dict, cfg: Dict) -> Dict:
    deltas = {t: summary[t]["median_delta_xvae_minus_ctx"]
              for t in ("G-raw", "G-site") if t in summary}
    hit = {t: bool(d >= 0.05) for t, d in deltas.items()}
    return {"median_delta": deltas, "passes": hit,
            "verdict": "HELPS" if any(hit.values()) else "NO GAIN"}


# ---------------------------------------------------------------------------
# Report and entry point
# ---------------------------------------------------------------------------

def _f(v, nd=3):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def render_report(cfg, meta, recon, verdict, e2_summary, ctx_con, n) -> str:
    res = meta.get("result", {})
    lines = [
        "# E4: frozen pan-CPTAC XVAE as context", "",
        f"Protocol `{cfg['protocol']}`; PDAC n={n}. Generated by "
        "`experiments/glyco/e4_frozen.py`.", "",
        "## Backbone", "",
        f"Checkpoint `{meta['checkpoint']}`; cohorts: "
        + ", ".join(f"{c} ({sum(v.values()) and max(v.values())})"
                    for c, v in meta["n_samples"].items() if c != "pdac") + ".", "",
        f"Epochs run {res.get('epochs_ran', '?')}, best epoch "
        f"{res.get('best_epoch', '?')}; val recon {_f(res.get('val_recon'))}.", "",
        "Fraction of each modality's backbone features observed in PDAC: "
        + ", ".join(f"{m} {v:.2f}" for m, v in meta.get("pdac_feature_overlap", {}).items())
        + ".", "",
        "## Reconstruction: can the frozen latent predict glyco?", "",
        f"Rule: median R² (xvae) − median R² (PCA context) ≥ 0.05 for G-raw or G-site → "
        f"**{verdict['verdict']}** "
        + "(" + ", ".join(f"{t}: {_f(d)}" for t, d in verdict["median_delta"].items())
        + ").", "",
        "| Target | " + " | ".join(VARIANTS) + " | Δ median (xvae − ctx) | "
        "share of features xvae > ctx |",
        "|---|" + "---:|" * (len(VARIANTS) + 2),
    ]
    for t, s in recon.items():
        cells = [_f(s["variants"].get(v, {}).get("median")) for v in VARIANTS]
        lines.append(f"| {t} | " + " | ".join(cells) + f" | "
                     f"{_f(s['median_delta_xvae_minus_ctx'])} | "
                     f"{_f(s['frac_features_xvae_better'], 2)} |")
    lines += ["", "Cells are median per-feature out-of-fold R² (5 seeds × 5 folds). "
              "`xvae_mlp` is the glyco decoder arm; `xvae_perm` the permuted null.", "",
              "## Augmentation: E2 with the frozen latent as Z", "",
              f"Gate (Z+G-trait − Z, OS): ΔC = {_f(e2_summary['gate']['mean_delta'])} "
              f"(CI {_f(e2_summary['gate']['ci'][0])} to "
              f"{_f(e2_summary['gate']['ci'][1])}) → **{e2_summary['gate']['verdict']}**. "
              "Full tables in `e4/e2_xvae/`.", "",
              "Context comparison on OS (fold-level C, paired):", "",
              df_to_md(ctx_con), ""]
    return "\n".join(lines)


def context_contrast(pca_dir: Path, xvae_dir: Path) -> pd.DataFrame:
    from experiments.glyco import survival as sv

    a = pd.read_csv(xvae_dir / "fold_metrics.csv")
    b = pd.read_csv(pca_dir / "fold_metrics.csv")
    rows = []
    for endpoint in ("os", "pN_positive", "lvi_present"):
        for arm in ("Z", "C+Z"):
            xa = a[(a.endpoint == endpoint) & (a.arm == arm)].set_index(["seed", "fold"])
            xb = b[(b.endpoint == endpoint) & (b.arm == arm)].set_index(["seed", "fold"])
            d = (xa["metric"] - xb["metric"].reindex(xa.index)).values
            mean, lo, hi = sv.nadeau_bengio_ci(d, int(xa.n_train.mean()),
                                               int(xa.n_test.mean()))
            rows.append({"endpoint": endpoint, "arm": arm,
                         "xvae": float(xa["metric"].mean()),
                         "pca": float(xb["metric"].mean()),
                         "delta": mean, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows).set_index(["endpoint", "arm"])


def run(out_root: Path, n_jobs: int = 4, smoke: bool = False) -> Dict:
    from experiments.glyco import e2_augmentation as e2

    cfg = load_config()
    out = out_root / "e4"
    out.mkdir(parents=True, exist_ok=True)
    meta = train_backbone(cfg, out_root, smoke=smoke)
    if not meta.get("checkpoint"):
        raise RuntimeError(f"Backbone training returned no checkpoint: {meta}")

    data = build_inputs(cfg)
    sh = cfg["shared"]
    splits = gf.make_splits(data["samples"], data["outcomes"][sh["split_strata"]],
                            sh["partition_seeds"], sh["n_folds"])
    if smoke:
        splits = splits[:2]
    z = pdac_latents(meta, data["samples"], splits, cfg)
    np.savez_compressed(out / ("latents_smoke.npz" if smoke else "latents.npz"),
                        **{f"{k[0]}_{k[1]}_{p}": v[i] for k, v in z.items()
                           for i, p in enumerate(("train", "test"))})

    parts = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_split_recon)(s, data, cfg, z[(s["seed"], s["fold"])])
        for s in splits)
    agg = aggregate(pd.concat(parts, ignore_index=True))
    agg.to_csv(out / "recon_per_feature.csv", index=False)
    recon = summarise_recon(agg, cfg)
    verdict = recon_verdict(recon, cfg)

    n_pcs = len(data["context"]) * cfg["e1"]["n_pcs_per_modality"]
    z_blocks = {k: latent_blocks(v[0], v[1], n_pcs, k[0])[0] for k, v in z.items()}
    e2_out = "e4/e2_xvae_smoke" if smoke else "e4/e2_xvae"
    e2_summary = e2.run(out_root, n_jobs=n_jobs, smoke=smoke, z_blocks=z_blocks,
                        out_name=e2_out, attribution=False)
    ctx_con = (context_contrast(out_root / "e2", out_root / e2_out)
               if not smoke else pd.DataFrame())

    summary = {"protocol": cfg["protocol"], "backbone": meta,
               "reconstruction": recon, "reconstruction_verdict": verdict,
               "gate": e2_summary["gate"],
               "context_contrast": ctx_con.reset_index().to_dict(orient="records")}
    write_json_atomic(out / ("summary_smoke.json" if smoke else "summary.json"), summary)
    if not smoke:
        (out / "REPORT.md").write_text(render_report(
            cfg, meta, recon, verdict, e2_summary, ctx_con.round(3),
            len(data["samples"])))
    return summary
