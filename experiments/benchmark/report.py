"""Secondary, sensitivity and descriptive tables.

Called by ``analyze.analyze``; it adds tables beside E1-E5 and never changes
them. Nothing here changes an estimand, family, delta or verdict rule: the
secondary estimands reuse the primary functions on other conditions, and the
descriptive tables carry no test.

Tables (written to ``<OUT>/analysis/<tier>/``):

Secondary estimands (Holm within families fixed by design, missing members
at p = 1 and ``not_run``):
  E1_secondary  E1 in the other regimes (redundant is the negative control).
                E1 already pools over rho, so there is one family per regime.
  E2_secondary  E2 in every other (regime, rho); one family of 5 x 3 each.
  E3_secondary  E3 at rho 0.5 in {redundant, unique} and at rho 0 in
                {synergistic, mixed} and {redundant, unique}; per metric, each a
                family of 2 regimes x 3 N, as in the primary E3.
Sensitivities (secondary, main block only):
  S_E1 / S_E2 / S_E3  the estimands recomputed inside each sensitivity variant
                (init_ms42/43/44 and their per-world seed mean; lr_3e-05 /
                lr_0.0001 / lr_0.0003; sup; noemb) on that block's own grid.
                Family members are the block's design operators. ``noemb``
                varies only self_attn and transformer_shared_cls; every other
                operator is read from the main block (it has no type embedding),
                and E3 is not recomputed (neither placement arm changes).
  S_vs_main     variant - main, per cell, for the operators the block varies
                (descriptive, 95% t-interval over worlds).
Descriptive (no test, no ranking):
  cells_vs_concat  every cell-level operator - concat contrast, per head
                and metric (head macro-F1, log-loss, linear and MLP probe F1).
  cell_levels   per-cell mean, SD and 95% t-interval over worlds of head
                macro-F1, accuracy, log-loss and both probes, for every block.
                Log-loss rows carry the log 3 reference; synergistic
                macro-F1 rows carry the idealised additive bound 7/9.
  A1_diag       synth_diag arms A-F x operators, classical RBF-SVM / GBM on raw
                features and on the true factors (oracle), head metrics, probes
                on z and on the concatenated per-modality posterior means.
  real_levels   real-data levels per (stage, cohort, arm, fusion) with the
                corrected 95% CI; pooled over the ranked cohorts.
  tier2_levels  external Tier-2 references per cohort and pooled; never ranked,
                no contrast, no verdict.
  capacity      parameter counts, wall time and peak memory per stage cell.
                Counts are trainable parameters as recorded by
                ``repr_metrics.capacity_report``: ``params_fusion`` is the fuser,
                ``params_head`` the predictive head, ``params_backbone`` = total -
                fusion (so it includes the head).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from experiments.benchmark import analyze as an
from experiments.benchmark.common import PAPER1_FUSIONS
from experiments.benchmark.synth import (
    DIAG_ARMS,
    DIAG_FUSIONS,
    INIT_EXTRA_MODEL_SEEDS,
    LR_SENS_FUSIONS,
    LR_SENS_REGIMES,
    LR_SENS_VALUES,
    N_GRID_FULL,
    NOEMB_FUSIONS,
    NOEMB_REGIMES,
    REGIMES_FULL,
    RHO_GRID_FULL,
    SENS_N,
    SENS_RHO,
    SUP_N,
    SUP_REGIMES,
    parse_arm,
)

REFERENCE = an.REFERENCE
GENERIC_NONLINEAR = an.GENERIC_NONLINEAR
HEAD_F1, HEAD_LL = an.HEAD_F1, an.HEAD_LL
PROBE_LIN, PROBE_MLP = an.PROBE_LIN, an.PROBE_MLP
CONTRAST_METRICS: Tuple[str, ...] = (HEAD_F1, HEAD_LL, PROBE_LIN, PROBE_MLP)
LEVEL_METRICS: Tuple[str, ...] = (
    HEAD_F1, "accuracy", HEAD_LL, PROBE_LIN, "test_probe_main_log_loss",
    PROBE_MLP, "test_probe_mlp_log_loss",
)
# Analytical controls (idealised modular sum, K = 3).
LOG3 = math.log(3.0)
ADDITIVE_F1_BOUND = 7.0 / 9.0
# Main-grid learning rate and model seed (sensitivity reference values).
MAIN_LR = 1e-4
MAIN_MODEL_SEED = 42

# Secondary E3 families: (rho, regime pair), each mirroring the primary
# "2 regimes x 3 N" family. The primary is rho 0.5 x {synergistic, mixed}.
E3_SECONDARY_GROUPS: Tuple[Tuple[float, Tuple[str, str]], ...] = (
    (0.5, ("redundant", "unique")),
    (0.0, ("synergistic", "mixed")),
    (0.0, ("redundant", "unique")),
)

# A1 arm table.
DIAG_ARM_DESIGN: Dict[str, Dict[str, Any]] = {
    "A_det_sup": {"variational": False, "recon": False, "kl": False, "supervision": "epoch 0"},
    "B_det_ae": {"variational": False, "recon": True, "kl": False, "supervision": "epoch 0"},
    "C_var_norecon_nokl": {"variational": True, "recon": False, "kl": False,
                           "supervision": "epoch 0"},
    "D_var_kl_norecon": {"variational": True, "recon": False, "kl": True,
                         "supervision": "epoch 0"},
    "E_xvae_joint": {"variational": True, "recon": True, "kl": True, "supervision": "epoch 0"},
    "F_xvae_vae_first": {"variational": True, "recon": True, "kl": True,
                         "supervision": "VAE-first"},
}
DIAG_REFERENCES: Tuple[str, ...] = (
    "classical_rbf_raw", "classical_gbm_raw",
    "classical_rbf_oracle_factors", "classical_gbm_oracle_factors",
)
DIAG_METRICS: Tuple[str, ...] = (
    HEAD_F1, "accuracy", HEAD_LL, PROBE_LIN, PROBE_MLP,
    "test_probe_modcat_f1", "test_probe_modcat_mlp_f1",
    "test_probe_main_log_loss", "test_probe_mlp_log_loss",
    "test_probe_modcat_log_loss", "test_probe_modcat_mlp_log_loss",
)

# Tier-2 methods as emitted by ``chiomics.baselines`` (``external.py``).
TIER2_METHODS: Tuple[str, ...] = (
    "concat_logit", "pca_logit", "concat_rf", "late_fusion_avg", "mofa", "diablo",
)
TIER2_METRICS: Tuple[str, ...] = (
    HEAD_F1, HEAD_LL, "accuracy", "balanced_accuracy", "auc", "brier",
)
REAL_LEVEL_METRICS: Tuple[str, ...] = (HEAD_F1, HEAD_LL, "accuracy", PROBE_LIN, PROBE_MLP)
CAP_PARAMS: Tuple[str, ...] = (
    "cap_n_params_total", "cap_n_params_fusion", "cap_n_params_head",
    "cap_n_params_backbone",
)

_NO_TEST_COLS = ("p_two_sided", "p_tost", "ci90_lo", "ci90_hi")


def _describe(values: Sequence[float], *, ratio: float = 0.0) -> Dict[str, Any]:
    """Estimate with its 95% CI and no test columns (descriptive tables).

    A single unit still reports its value as ``mean`` (no interval).
    """
    out = an.estimate(values, ratio=ratio)
    for key in _NO_TEST_COLS:
        out.pop(key, None)
    if out["n_units"] == 1:
        out["mean"] = float(np.asarray(
            [v for v in values if np.isfinite(v)], dtype=float)[0])
    return out


# ---- Secondary estimands (other regimes and rho) ---------------------------
def secondary_estimands(wide: pd.DataFrame, *, block: str,
                        n_grid: Sequence[int]) -> Dict[str, pd.DataFrame]:
    e1 = [an.e1_interaction(wide, regime=r, block=block, n_grid=n_grid)
          for r in REGIMES_FULL if r != "synergistic"]
    e2 = [an.e2_specialised_vs_generic(
              wide, regime=r, rho=rho, block=block, n_grid=n_grid,
              family=f"E2:{block}:{r}:rho{rho}")
          for r in REGIMES_FULL for rho in RHO_GRID_FULL
          if (r, rho) != ("synergistic", 0.5)]
    e3 = [an.e3_placement(wide, regimes=regs, rho=rho, block=block, n_grid=n_grid,
                          family_tag=f"{block}:rho{rho}:{'+'.join(regs)}")
          for rho, regs in E3_SECONDARY_GROUPS]
    return {
        "E1_secondary": _tag(e1, role="secondary"),
        "E2_secondary": _tag(e2, role="secondary"),
        "E3_secondary": _tag(e3, role="secondary"),
    }


def _tag(frames: Sequence[pd.DataFrame], **cols: Any) -> pd.DataFrame:
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    for key, value in cols.items():
        out.insert(0, key, value)
    return out


# ---- Descriptive cell tables -----------------------------------------------
def _sel(wide: pd.DataFrame, **spec: Any) -> pd.DataFrame:
    m = np.ones(len(wide), dtype=bool)
    for k, v in spec.items():
        m &= (wide[k] == v).to_numpy()
    return wide[m]


def cells_vs_concat(wide: pd.DataFrame, *, block: str) -> pd.DataFrame:
    """Every cell-level operator - concat contrast, per head (descriptive)."""
    sub = wide[wide["block"] == block]
    rows = []
    keys = sorted(set(zip(sub["regime"], sub["rho"], sub["n"], sub["head"])))
    for regime, rho, n, head in keys:
        base = {"regime": regime, "rho": rho, "n": n, "head": head}
        cell = _sel(sub, **base)
        for f in [x for x in PAPER1_FUSIONS if x != REFERENCE and x in set(cell["fusion"])]:
            for metric in CONTRAST_METRICS:
                if metric not in cell:
                    continue
                d = an._paired(cell, {"fusion": f}, {"fusion": REFERENCE}, metric)
                rows.append({"estimand": "cell_vs_concat", "block": block, **base,
                             "fusion": f, "metric": metric, **_describe(d.to_numpy())})
    return pd.DataFrame(rows)


def _reference(metric: str, regime: str) -> Tuple[Optional[str], float]:
    if metric.endswith("log_loss"):
        return "log 3 (uniform prediction; CE-optimal additive model, idealised)", LOG3
    if metric == HEAD_F1 and regime == "synergistic":
        return "7/9 (best additive rule, idealised modular sum)", ADDITIVE_F1_BOUND
    return None, np.nan


def cell_levels(wide: pd.DataFrame) -> pd.DataFrame:
    """Per-cell levels over worlds, every block (descriptive)."""
    keys = ["block", "regime", "rho", "n", "head", "lr", "ms", "fusion"]
    rows = []
    for key, grp in wide.groupby(keys, dropna=False, sort=True):
        info = dict(zip(keys, key))
        n_error = int(grp["error"].notna().sum()) if "error" in grp else 0
        for metric in LEVEL_METRICS:
            if metric not in grp:
                continue
            vals = grp[metric].dropna().to_numpy(dtype=float)
            n = int(vals.size)
            mean = float(vals.mean()) if n else np.nan
            sd = float(vals.std(ddof=1)) if n > 1 else np.nan
            half = (float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)) if n > 1 else np.nan
            ref_name, ref = _reference(metric, info["regime"])
            better = np.nan
            if ref_name is not None and n:
                better = float(np.mean(vals < ref) if metric.endswith("log_loss")
                               else np.mean(vals > ref))
            rows.append({**info, "metric": metric, "n_worlds": n, "n_error": n_error,
                         "mean": mean, "sd": sd, "ci95_lo": mean - half,
                         "ci95_hi": mean + half, "reference": ref_name,
                         "reference_value": ref, "mean_minus_reference": mean - ref,
                         "frac_better_than_reference": better})
    return pd.DataFrame(rows)


# ---- Sensitivity blocks ------------------------------------------------------
# Per block: regimes, N grid, design operators and the operators it varies.
SENS_SPECS: Dict[str, Dict[str, Tuple]] = {
    "init": {"regimes": REGIMES_FULL, "n": (SENS_N,), "ops": PAPER1_FUSIONS,
             "varied": PAPER1_FUSIONS},
    "lr": {"regimes": LR_SENS_REGIMES, "n": (SENS_N,), "ops": LR_SENS_FUSIONS,
           "varied": LR_SENS_FUSIONS},
    "sup": {"regimes": SUP_REGIMES, "n": SUP_N, "ops": PAPER1_FUSIONS,
            "varied": PAPER1_FUSIONS},
    "noemb": {"regimes": NOEMB_REGIMES, "n": N_GRID_FULL, "ops": PAPER1_FUSIONS,
              "varied": NOEMB_FUSIONS},
}


def _restrict(wide: pd.DataFrame, block: str, spec: Mapping[str, Tuple]) -> pd.DataFrame:
    m = ((wide["block"] == block) & (wide["rho"] == SENS_RHO)
         & wide["regime"].isin(spec["regimes"]) & wide["n"].isin(spec["n"])
         & wide["fusion"].isin(spec["ops"]))
    return wide[m].copy()


def _seed_mean(frames: Sequence[pd.DataFrame], metrics: Sequence[str]) -> pd.DataFrame:
    """Per-world mean over model seeds; a cell needs every seed."""
    keys = ["regime", "rho", "n", "head", "fusion", "seed"]
    stacked = pd.concat(frames, ignore_index=True)
    cols = [m for m in metrics if m in stacked]
    grp = stacked.groupby(keys)
    out = grp[cols].mean().reset_index()
    full = grp[cols].count().reset_index()
    for c in cols:
        out.loc[full[c].to_numpy() < len(frames), c] = np.nan
    return out


def sensitivity_variants(wide: pd.DataFrame) -> List[Tuple[str, str, pd.DataFrame]]:
    """(sensitivity, variant label, frame with ``block`` = label)."""
    out: List[Tuple[str, str, pd.DataFrame]] = []
    metrics = [m for m in CONTRAST_METRICS if m in wide]

    spec = SENS_SPECS["init"]
    seeds = []
    ref = _restrict(wide, "main", spec)
    seeds.append(ref)
    out.append(("init", f"init_ms{MAIN_MODEL_SEED}", ref))
    for ms in INIT_EXTRA_MODEL_SEEDS:
        f = _restrict(wide, "init", spec)
        f = f[f["ms"] == ms]
        seeds.append(f)
        out.append(("init", f"init_ms{ms}", f))
    out.append(("init", "init_seedmean", _seed_mean(seeds, metrics)))

    spec = SENS_SPECS["lr"]
    for lr in sorted((*LR_SENS_VALUES, MAIN_LR)):
        if np.isclose(lr, MAIN_LR):
            f = _restrict(wide, "main", spec)
        else:
            f = _restrict(wide, "lr", spec)
            f = f[np.isclose(f["lr"].astype(float), lr)]
        out.append(("lr", f"lr_{lr:g}", f))

    out.append(("sup", "sup", _restrict(wide, "sup", SENS_SPECS["sup"])))

    spec = SENS_SPECS["noemb"]
    base = _restrict(wide, "main", spec)
    base = base[~base["fusion"].isin(spec["varied"])]
    varied = _restrict(wide, "noemb", spec)
    varied = varied[varied["fusion"].isin(spec["varied"])]
    out.append(("noemb", "noemb", pd.concat([base, varied], ignore_index=True)))

    labelled = []
    for sens, label, frame in out:
        frame = frame.copy()
        frame["block"] = label
        labelled.append((sens, label, frame))
    return labelled


def sensitivity_tables(wide: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    e1, e2, e3, vs_main = [], [], [], []
    main = wide[wide["block"] == "main"]
    for sens, label, frame in sensitivity_variants(wide):
        spec = SENS_SPECS[sens]
        varied = [f for f in spec["varied"] if f != REFERENCE]
        tags = {"sensitivity": sens, "variant": label}
        for regime in spec["regimes"]:
            e1.append(_tag([an.e1_interaction(
                frame, regime=regime, block=label, n_grid=spec["n"],
                rho_grid=(SENS_RHO,), operators=varied)], **tags))
        e2_ops = [f for f in an.E2_OPERATORS if f in varied]
        if "synergistic" in spec["regimes"] and e2_ops and GENERIC_NONLINEAR in spec["ops"]:
            e2.append(_tag([an.e2_specialised_vs_generic(
                frame, rho=SENS_RHO, block=label, n_grid=spec["n"], operators=e2_ops)],
                **tags))
        e3_regs = [r for r in an.E3_REGIMES if r in spec["regimes"]]
        if e3_regs and {REFERENCE, GENERIC_NONLINEAR} & set(spec["varied"]):
            e3.append(_tag([an.e3_placement(frame, regimes=e3_regs, rho=SENS_RHO,
                                            block=label, n_grid=spec["n"])], **tags))
        is_ref = label in (f"init_ms{MAIN_MODEL_SEED}", f"lr_{MAIN_LR:g}", "init_seedmean")
        if is_ref:
            continue
        for regime in spec["regimes"]:
            for n in spec["n"]:
                for head in ("linear", "mlp"):
                    for f in spec["varied"]:
                        cell = {"regime": regime, "rho": SENS_RHO, "n": n, "head": head,
                                "fusion": f}
                        for metric in CONTRAST_METRICS:
                            if metric not in frame or metric not in main:
                                continue
                            a = _sel(frame, **cell).set_index("seed")[metric]
                            b = _sel(main, **cell).set_index("seed")[metric]
                            j = pd.concat([a.rename("a"), b.rename("b")], axis=1,
                                          join="inner")
                            vs_main.append({"estimand": "variant_vs_main", **tags, **cell,
                                            "metric": metric,
                                            **_describe((j["a"] - j["b"]).to_numpy())})
    return {"S_E1": _tag(e1, role="sensitivity"), "S_E2": _tag(e2, role="sensitivity"),
            "S_E3": _tag(e3, role="sensitivity"), "S_vs_main": pd.DataFrame(vs_main)}


# ---- A1 diagnostic -------------------------------------------------------------
def diag_table(diag: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """A1 summary over the diagnostic worlds (design-enumerated) and per-world values."""
    sub = diag[diag["metric"].isin([*DIAG_METRICS, "error"])]
    per_world = sub.pivot_table(index=["arm", "fusion", "seed"], columns="metric",
                                values="value", aggfunc="first").reset_index()
    members = [("diag_ref", r) for r in DIAG_REFERENCES]
    members += [(a, f) for a in DIAG_ARMS for f in DIAG_FUSIONS]
    members += sorted({(a, f) for a, f in zip(per_world["arm"], per_world["fusion"])}
                      - set(members))
    rows = []
    for arm, fusion in members:
        grp = per_world[(per_world["arm"] == arm) & (per_world["fusion"] == fusion)]
        if arm == "diag_ref":
            kind = "oracle_factors" if fusion.endswith("oracle_factors") else "classical_raw"
        else:
            kind = "neural"
        design = DIAG_ARM_DESIGN.get(arm, {})
        n_error = int(grp["error"].notna().sum()) if "error" in grp else 0
        metrics = (HEAD_F1,) if arm == "diag_ref" else DIAG_METRICS
        for metric in metrics:
            vals = grp[metric].dropna().to_numpy(dtype=float) if metric in grp else []
            vals = np.asarray(vals, dtype=float)
            n = int(vals.size)
            rows.append({
                "arm": arm, "kind": kind, "fusion": fusion,
                "variational": design.get("variational"), "recon": design.get("recon"),
                "kl": design.get("kl"), "supervision": design.get("supervision"),
                "metric": metric, "n_worlds": n, "n_error": n_error,
                "mean": float(vals.mean()) if n else np.nan,
                "sd": float(vals.std(ddof=1)) if n > 1 else np.nan,
                "min": float(vals.min()) if n else np.nan,
                "max": float(vals.max()) if n else np.nan,
                "status": "ran" if n else "not_run",
            })
    return {"A1_diag": pd.DataFrame(rows), "A1_diag_per_world": per_world}


# ---- Real-data levels and Tier-2 ------------------------------------------------
def _levels(values: pd.Series, *, cohorts: Sequence[str], ratio: float
            ) -> List[Dict[str, Any]]:
    """Per cohort and pooled (cohort mean per (partition, fold); needs all)."""
    out = []
    present = set(values.index.get_level_values("cohort")) if len(values) else set()
    for c in sorted(present):
        out.append({"cohort": c, **_describe(values.xs(c, level="cohort").to_numpy(),
                                             ratio=ratio)})
    if present >= set(cohorts):
        pooled = values.unstack("cohort")[list(cohorts)].mean(axis=1, skipna=False).dropna()
        out.append({"cohort": "pooled", **_describe(pooled.to_numpy(), ratio=ratio)})
    return out


def real_levels(frames: Mapping[str, pd.DataFrame],
                ratio: float = an.REAL_RATIO_PRIMARY) -> pd.DataFrame:
    rows = []
    for stage, df in frames.items():
        for (arm, fusion), grp in df[df["metric"].isin(REAL_LEVEL_METRICS)].groupby(
                ["arm", "fusion"]):
            for metric, mg in grp.groupby("metric"):
                vals = mg.groupby(["cohort", "seed", "fold"])["value"].first().dropna()
                for r in _levels(vals, cohorts=an.RANKED_COHORTS, ratio=ratio):
                    rows.append({"stage": stage, "arm": arm, "fusion": fusion,
                                 "metric": metric, **r})
    return pd.DataFrame(rows)


def tier2_table(ext: pd.DataFrame, ratio: float = an.REAL_RATIO_PRIMARY) -> pd.DataFrame:
    """Tier-2 references (never ranked): levels per cohort and pooled.

    ``diablo_proxy`` folds (no R bridge) stay a separate, flagged method and are
    never merged into ``diablo``.
    """
    ext = ext[ext["arm"] != "tier2"]  # resume marker rows
    errors = ext[ext["metric"] == "error"]
    methods = list(TIER2_METHODS) + sorted(set(ext["arm"]) - set(TIER2_METHODS))
    rows = []
    for method in methods:
        grp = ext[ext["arm"] == method]
        family = grp["fusion"].iloc[0] if len(grp) else None
        n_err = int(len(errors[errors["arm"] == method]))
        for metric in TIER2_METRICS:
            vals = grp[grp["metric"] == metric].groupby(
                ["cohort", "seed", "fold"])["value"].first().dropna()
            levels = _levels(vals, cohorts=an.RANKED_COHORTS, ratio=ratio)
            if not levels:
                levels = [{"cohort": None, **_describe([], ratio=ratio)}]
            for r in levels:
                rows.append({"estimand": "tier2", "ranked": False, "method": method,
                             "family": family, "is_proxy": method == "diablo_proxy",
                             "metric": metric, "n_error_rows": n_err, **r})
    return pd.DataFrame(rows)


# ---- Capacity -------------------------------------------------------------------
def capacity_table(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Parameter counts, wall time and peak memory per stage cell."""
    rows = []
    for stage, df in frames.items():
        if df is None or df.empty:
            continue
        df = df.copy()
        if stage == "synth_worlds":
            parsed = df["arm"].map(parse_arm)
            df = df[parsed.notna()].copy()
            parsed = parsed[parsed.notna()]
            df["block"] = [p["block"] for p in parsed]
            df["n"] = [p["n"] for p in parsed]
            df["head"] = [p["head"] for p in parsed]
            df["lr"] = [p["lr"] for p in parsed]
            df["ms"] = [p["ms"] for p in parsed]
            df["n"] = df["n"].astype("Int64")
            keys = ["block", "n", "head", "lr", "ms", "fusion"]
        else:
            df["head"] = np.where(df["arm"].astype(str).str.contains("mlp"), "mlp", "linear")
            keys = ["arm", "head", "fusion"] if stage == "synth_diag" else \
                ["cohort", "arm", "head", "fusion"]
        if stage == "synth_diag":
            df = df[df["arm"] != "diag_ref"]
        unit = ["seed", "fold", "model_seed"]
        for key, grp in df.groupby(keys, dropna=False, sort=True):
            info = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            per_fit = grp.pivot_table(index=unit, columns="metric", values="value",
                                      aggfunc="first")
            if HEAD_F1 not in per_fit and "runtime_s" not in per_fit:
                continue
            row: Dict[str, Any] = {"stage": stage, **info, "n_fits": len(per_fit)}
            for p in CAP_PARAMS:
                v = per_fit[p].dropna() if p in per_fit else pd.Series(dtype=float)
                short = p.replace("cap_n_params_", "params_")
                row[short] = float(v.median()) if len(v) else np.nan
                if p in ("cap_n_params_total", "cap_n_params_fusion"):
                    row[f"{short}_min"] = float(v.min()) if len(v) else np.nan
                    row[f"{short}_max"] = float(v.max()) if len(v) else np.nan
            rt = per_fit["runtime_s"].dropna() if "runtime_s" in per_fit else pd.Series(
                dtype=float)
            row.update({
                "runtime_s_mean": float(rt.mean()) if len(rt) else np.nan,
                "runtime_s_median": float(rt.median()) if len(rt) else np.nan,
                "runtime_s_p90": float(rt.quantile(0.9)) if len(rt) else np.nan,
                "gpu_hours": float(rt.sum() / 3600.0) if len(rt) else np.nan,
            })
            mem = per_fit["peak_mem_bytes"].dropna() / 2**20 if "peak_mem_bytes" in per_fit \
                else pd.Series(dtype=float)
            row["peak_mem_mb_median"] = float(mem.median()) if len(mem) else np.nan
            row["peak_mem_mb_max"] = float(mem.max()) if len(mem) else np.nan
            if "epochs_ran" in grp:
                ep = grp[grp["metric"] == HEAD_F1]["epochs_ran"].dropna()
                row["epochs_ran_mean"] = float(ep.mean()) if len(ep) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ---- Driver hook ----------------------------------------------------------------
def build(out_dir, tier: str, *, block: str) -> Dict[str, pd.DataFrame]:
    """Every table in this module, from whichever stages exist."""
    tables: Dict[str, pd.DataFrame] = {}
    stages = {s: an.read_stage(out_dir, s, tier) for s in (
        "synth_worlds", "synth_diag", "subtype", "real_mech", "subtype_sup")}
    stages = {k: v for k, v in stages.items() if v is not None and not v.empty}
    synth = stages.get("synth_worlds")
    if synth is not None:
        wide = an.synth_wide(synth)
        tables.update(secondary_estimands(wide, block=block, n_grid=an._n_grid(tier)))
        tables["cells_vs_concat"] = cells_vs_concat(wide, block=block)
        if block == "main" and tier != "smoke":
            tables.update(sensitivity_tables(wide))
        tables["cell_levels"] = cell_levels(an.synth_wide(synth, metrics=LEVEL_METRICS))
    if "synth_diag" in stages:
        tables.update(diag_table(stages["synth_diag"]))
    real = {k: stages[k] for k in ("subtype", "real_mech", "subtype_sup") if k in stages}
    if real:
        tables["real_levels"] = real_levels(real)
    for name, ext in an.tier2_stages(out_dir, tier).items():
        tables[f"{name}_levels"] = tier2_table(ext)
    cap = capacity_table(stages)
    if not cap.empty:
        tables["capacity"] = cap
    return tables


def summary_lines(tables: Mapping[str, pd.DataFrame], *, block: str = "main") -> List[str]:
    """SUMMARY.md section for the tables of this module (appended after E1-E5)."""
    names = [n for n in (
        "E1_secondary", "E2_secondary", "E3_secondary", "S_E1", "S_E2", "S_E3",
        "S_vs_main", "cells_vs_concat", "cell_levels", "A1_diag", "A1_diag_per_world",
        "real_levels", "tier2_levels", "tier2_cc_levels",
        "tier2_sens_levels", "tier2_sens_cc_levels", "tier2_sens_delta",
        "tier2_sens_cc_delta", "capacity") if n in tables]
    if not names:
        return []
    lines = ["# Secondary, sensitivity and descriptive tables", "",
             "Written beside E1-E5 (see `report.py`): " + ", ".join(
                 f"`{n}.csv`" for n in names) + ".", ""]
    incomplete = sorted({
        fam for n in ("E1_secondary", "E2_secondary", "E3_secondary", "S_E1", "S_E2", "S_E3")
        if n in tables and "family_complete" in tables[n]
        for fam in tables[n].loc[~tables[n]["family_complete"].astype(bool), "family"]
    })
    if incomplete:
        lines += [f"**Incomplete secondary / sensitivity families** ({len(incomplete)}): "
                  + ", ".join(f"`{f}`" for f in incomplete), ""]
    diag = tables.get("A1_diag")
    if diag is not None and not diag.empty:
        piv = diag[diag["metric"].isin([HEAD_F1, PROBE_LIN, PROBE_MLP, "test_probe_modcat_f1",
                                        "test_probe_modcat_mlp_f1"])].pivot_table(
            index=["arm", "fusion"], columns="metric", values="mean", aggfunc="first",
            sort=False).reset_index()
        lines += ["## A1 diagnostic (mean over the diagnostic worlds; macro-F1)", "",
                  an._markdown_table(piv.round(4)), ""]
    t2 = tables.get("tier2_levels")
    if t2 is not None and not t2.empty:
        piv = t2[t2["metric"] == HEAD_F1].pivot_table(
            index="method", columns="cohort", values="mean", aggfunc="first",
            sort=False).reset_index()
        lines += ["## Tier-2 references (test macro-F1; never ranked)", "",
                  an._markdown_table(piv.round(4)), ""]
    cap = tables.get("capacity")
    if cap is not None and not cap.empty and "block" in cap:
        syn = cap[(cap["stage"] == "synth_worlds") & (cap["block"] == block)]
        if not syn.empty:
            piv = syn.pivot_table(index=["fusion", "head", "params_total", "params_fusion"],
                                  columns="n", values="runtime_s_mean",
                                  aggfunc="first").reset_index()
            piv.columns = [f"runtime_s_n{int(c)}" if isinstance(c, (int, float, np.number))
                           else str(c) for c in piv.columns]
            lines += [f"## Capacity (synth_worlds `{block}`; mean wall time per fit)", "",
                      an._markdown_table(piv.round(1)), ""]
    return lines
