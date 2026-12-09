"""Pre-specified ablation contrasts (``protocol.CONTRASTS``) on partition means.

* Analysis unit: mean over outer folds within a partition seed.
* Effect = sign * (arm - reference); positive means the mechanism/step helps.
* Holm within (cohort, metric, family); TOST at +/- ``equivalence_margin``.
* Verdicts: helps | hurts | equivalent | inconclusive (inferential metrics only;
  other metrics get descriptive mean effects).

    python -m experiments.ablations.analyze --stage-out outputs/ablations/full
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from experiments.ablations import protocol as S
from experiments.common.results import holm_adjust

INFERENTIAL_METRICS = ("probe_macro_f1", "head_macro_f1")
DESCRIPTIVE_METRICS = ("val_recon", "kl_frac_active_mean", "val_kl", "n_params_total", "runtime_s")
VERDICT_NAMES = {"superior": "helps", "inferior": "hurts"}


def paired_ttest_two_sided(deltas: Sequence[float]) -> float:
    """Two-sided p-value for H0: mean(delta)=0 (Student t). NaN if underpowered."""
    from scipy import stats

    arr = np.asarray(list(deltas), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan")
    if float(np.std(arr, ddof=1)) <= 0.0:
        return 0.0 if abs(float(np.mean(arr))) > 0.0 else 1.0
    return float(stats.ttest_1samp(arr, popmean=0.0).pvalue)


def tost_equivalence_p(
    deltas: Sequence[float],
    delta: float,
) -> Dict[str, float]:
    """Two one-sided tests for equivalence within ±delta.

    Returns lower/upper one-sided p-values and the TOST max-p (equivalence p).
    """
    from scipy import stats

    arr = np.asarray(list(deltas), dtype=float)
    arr = arr[np.isfinite(arr)]
    margin = float(abs(delta))
    if arr.size < 2 or not np.isfinite(margin) or margin <= 0.0:
        return {
            "p_lower": float("nan"),
            "p_upper": float("nan"),
            "p_tost": float("nan"),
            "mean": float("nan"),
        }
    mean = float(np.mean(arr))
    # Lower: H0 mean <= -margin vs H1 mean > -margin
    p_lower = float(
        stats.ttest_1samp(arr, popmean=-margin, alternative="greater").pvalue
    )
    # Upper: H0 mean >= +margin vs H1 mean < +margin
    p_upper = float(
        stats.ttest_1samp(arr, popmean=margin, alternative="less").pvalue
    )
    return {
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": float(max(p_lower, p_upper)),
        "mean": mean,
    }


def contrast_verdict(
    *,
    mean_delta: float,
    p_two_sided_holm: float,
    p_tost: float,
    alpha: float = 0.05,
) -> str:
    """Map tests to superior / inferior / equivalent / inconclusive.

    Directional Holm significance wins over TOST; superior/inferior are
    mutually exclusive on the sign of ``mean_delta``.
    """
    if np.isfinite(p_two_sided_holm) and p_two_sided_holm < float(alpha):
        if float(mean_delta) > 0.0:
            return "superior"
        if float(mean_delta) < 0.0:
            return "inferior"
    if np.isfinite(p_tost) and p_tost < float(alpha):
        return "equivalent"
    return "inconclusive"


def read_results(stage_out: Path) -> pd.DataFrame:
    rp = Path(stage_out) / "results.parquet"
    if rp.is_file():
        try:
            return pd.read_parquet(rp)
        except Exception:  # noqa: BLE001
            pass
    csv = rp.with_suffix(".csv")
    return pd.read_csv(csv) if csv.is_file() else pd.DataFrame()


def expand_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Copy canonical rows under each alias id (e.g. L5 <- BASE, K4 <- L4)."""
    extra = []
    for alias, canonical in S.arm_aliases().items():
        if alias == canonical:
            continue
        rows = df[df["arm"] == canonical]
        if rows.empty:
            continue
        rows = rows.copy()
        rows["arm"] = alias
        arm = S.arm_by_id(alias)
        rows["experiment"] = arm.group
        rows["family"] = arm.name
        extra.append(rows)
    return pd.concat([df, *extra], ignore_index=True) if extra else df


def partition_means(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["metric"].astype(str) != "error"].copy()
    if ok.empty:
        return pd.DataFrame(
            columns=["arm", "cohort", "regime", "partition_seed", "metric", "value", "n_folds"]
        )
    ok["partition_seed"] = ok["partition_seed"].fillna(ok["seed"]).astype(int)
    ok["value"] = pd.to_numeric(ok["value"], errors="coerce")
    grp = ok.groupby(["arm", "cohort", "regime", "partition_seed", "metric"], dropna=False)
    out = grp["value"].agg(["mean", "count"]).reset_index()
    return out.rename(columns={"mean": "value", "count": "n_folds"})


def add_best_single_assay(pm: pd.DataFrame, primary: str) -> pd.DataFrame:
    """Add ``L0_best`` / ``L1_best`` pseudo-arms: the assay with the highest mean
    primary metric over partitions (chosen on test, i.e. optimistic for the
    unimodal side, so L2-vs-best is a conservative test of fusion)."""
    extra = []
    for arm in ("L0", "L1"):
        sub = pm[(pm["arm"] == arm) & (pm["regime"] != S.MULTI_REGIME)]
        for cohort, cdf in sub.groupby("cohort"):
            prim = cdf[cdf["metric"] == primary]
            if prim.empty:
                continue
            best = prim.groupby("regime")["value"].mean().idxmax()
            rows = cdf[cdf["regime"] == best].copy()
            rows["arm"] = f"{arm}_best"
            rows["best_assay"] = best
            rows["regime"] = S.MULTI_REGIME
            extra.append(rows)
    return pd.concat([pm, *extra], ignore_index=True) if extra else pm


def build_contrasts(pm: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    alpha = float(cfg.get("alpha", 0.05))
    margin = float(cfg.get("equivalence_margin", 0.02))
    multi = pm[pm["regime"] == S.MULTI_REGIME]
    metrics = [m for m in (*INFERENTIAL_METRICS, *DESCRIPTIVE_METRICS) if m in set(multi["metric"])]
    rows: List[Dict[str, Any]] = []
    for cohort in sorted(multi["cohort"].dropna().unique()):
        cdf = multi[multi["cohort"] == cohort]
        for metric in metrics:
            mdf = cdf[cdf["metric"] == metric]
            values = {
                arm: dict(zip(g["partition_seed"].astype(int), g["value"].astype(float)))
                for arm, g in mdf.groupby("arm")
            }
            for arm, ref, sign, family in S.CONTRASTS:
                a, r = values.get(arm), values.get(ref)
                if not a or not r:
                    continue
                seeds = sorted(set(a) & set(r))
                deltas = [sign * (a[s] - r[s]) for s in seeds]
                if not deltas:
                    continue
                row = {
                    "cohort": cohort, "metric": metric, "family": family, "arm": arm,
                    "reference": ref, "sign": sign, "n_partitions": len(deltas),
                    "arm_mean": float(np.mean([a[s] for s in seeds])),
                    "reference_mean": float(np.mean([r[s] for s in seeds])),
                    "mean_effect": float(np.mean(deltas)),
                    "sd_effect": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
                    "inferential": metric in INFERENTIAL_METRICS,
                }
                if row["inferential"]:
                    row["p_two_sided"] = paired_ttest_two_sided(deltas)
                    row["p_tost"] = tost_equivalence_p(deltas, margin)["p_tost"]
                    row["margin"] = margin
                rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    out["verdict"] = ""
    inf = out[out["inferential"]]
    for _, idx in inf.groupby(["cohort", "metric", "family"]).groups.items():
        idx = list(idx)
        adj = holm_adjust(out.loc[idx, "p_two_sided"].fillna(1.0).tolist())
        out.loc[idx, "p_holm"] = adj
        for i, p_adj in zip(idx, adj):
            v = contrast_verdict(
                mean_delta=float(out.at[i, "mean_effect"]),
                p_two_sided_holm=float(p_adj),
                p_tost=float(out.at[i, "p_tost"]),
                alpha=alpha,
            )
            out.at[i, "verdict"] = VERDICT_NAMES.get(v, v)
    return out


def arm_summary(pm: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over partitions per arm x cohort x regime x metric."""
    if pm.empty:
        return pm
    grp = pm.groupby(["arm", "cohort", "regime", "metric"], dropna=False)["value"]
    out = grp.agg(["mean", "std", "count"]).reset_index()
    return out.rename(columns={"count": "n_partitions"})


def run(stage_out: Path, out_dir: Optional[Path] = None) -> Path:
    stage_out = Path(stage_out)
    out_dir = Path(out_dir) if out_dir else stage_out / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = S.load_analysis_config()
    df = read_results(stage_out)
    if df.empty:
        print(f"No results in {stage_out}")
        return out_dir
    df = expand_aliases(df)
    pm = add_best_single_assay(partition_means(df), cfg.get("primary_metric", "probe_macro_f1"))
    pm.to_csv(out_dir / "partition_means.csv", index=False)
    arm_summary(pm).to_csv(out_dir / "arm_summary.csv", index=False)
    contrasts = build_contrasts(pm, cfg)
    contrasts.to_csv(out_dir / "contrasts.csv", index=False)
    errors = df[df["metric"].astype(str) == "error"]
    errors.to_csv(out_dir / "error_cells.csv", index=False)
    print(f"Analysis written to {out_dir} ({len(contrasts)} contrasts, {len(errors)} error cells)")
    return out_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-out", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    ns = p.parse_args(argv)
    run(ns.stage_out, ns.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
