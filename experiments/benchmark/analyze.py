"""Estimands E1-E5 and the descriptive tables.

  python -m experiments.benchmark.analyze --out-dir <OUT> --tier full

Reads ``<OUT>/<stage>/<tier>/results.*`` and writes ``<OUT>/analysis/<tier>/``:
one CSV per table, ``estimands.json`` and ``SUMMARY.md``. Secondary, sensitivity
and descriptive tables come from ``report.py``.

Primary (synthetic, unit = world, paired within world):
  E1  fusion x head interaction I_F = (F_lin - concat_lin) - (F_mlp - concat_mlp),
      synergistic regime, per-world mean over N x rho; Holm over 7 operators.
  E2  F - concat_mlp, linear head, synergistic rho 0.5, each N; Holm over 5 x 3.
  E3  placement A (concat_mlp + linear) - B (concat + MLP head) on head F1,
      head log-loss, linear probe F1, MLP probe F1; synergistic + mixed, rho 0.5,
      each N; Holm per metric over 6.
Secondary (real; corrected repeated-CV test on 25 (partition, fold) deltas):
  E4  concat MLP head - linear head, pooled over the ranked cohorts (R-main).
  E5  each operator - concat, pooled and per cohort (R-main, R-mech full/excl);
      R-mech floors (full - best single; excl - best remaining single).
Effects: 95% CI. Equivalence: TOST at delta = 0.02 (E2, E3 head F1, pooled
E4/E5 only).

Every Holm family is enumerated from the design. A member without a result enters
with p = 1 and is reported ``not_run``; rows carry ``family_size``,
``family_n_run`` and ``family_complete``. Two-sided and TOST p-values are adjusted
separately within the same family. Floors and real-data E3 are estimates only.
Log-loss verdicts read a lower value as better (``better_direction``).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from experiments.common.results import holm_adjust
from experiments.benchmark.common import (
    PAPER1_FUSIONS,
    completion_stamp_path,
)
from experiments.benchmark.real import SUP_FUSIONS
from experiments.benchmark.synth import (
    CONFIRMATORY_WORLD_SEEDS,
    INIT_EXTRA_MODEL_SEEDS,
    LR_SENS_VALUES,
    N_GRID_FULL,
    N_GRID_SMOKE,
    SENS_N,
    SENS_RHO,
    parse_arm,
)

logger = logging.getLogger(__name__)

DELTA = 0.02
ALPHA = 0.05
REFERENCE = "concat"
GENERIC_NONLINEAR = "concat_mlp"
E2_OPERATORS = (
    "lowrank_bilinear",
    "affine_product_rms",
    "modality_mlp_softattn",
    "self_attn",
    "transformer_shared_cls",
)
RANKED_COHORTS = ("brca", "ucec", "stad", "sarc")
EXCL_COHORTS = ("brca", "ucec", "stad")
# Predefined family members (never derived from the data).
E1_OPERATORS = tuple(f for f in PAPER1_FUSIONS if f != REFERENCE)
SUP_OPERATORS = tuple(f for f in SUP_FUSIONS if f != REFERENCE)
E3_REGIMES = ("synergistic", "mixed")
# Corrected test ratio n_test / n_fit: 0.2 / (0.8 * 0.75) = 1/3 with 5 outer folds
# and a 0.25 validation split (primary); n_test / outer train = 0.25 (sensitivity).
REAL_RATIO_PRIMARY = 0.2 / (0.8 * 0.75)
REAL_RATIO_SENSITIVITY = 0.25
HEAD_F1 = "macro_f1"
HEAD_LL = "log_loss"
PROBE_LIN = "test_probe_main_f1"
PROBE_MLP = "test_probe_mlp_f1"
# Metrics where a smaller value is better; their verdicts are read that way.
LOWER_IS_BETTER = frozenset({HEAD_LL})
E3_METRICS = (HEAD_F1, HEAD_LL, PROBE_LIN, PROBE_MLP)
# Full-tier unit counts per member: 20 worlds; 5 partitions x 5 folds.
N_WORLDS_FULL = len(CONFIRMATORY_WORLD_SEEDS)
N_REAL_UNITS_FULL = 25
# A1 diagnostic metrics (head, probes on z, probes on concatenated
# per-modality posterior means).
A1_METRICS = (HEAD_F1, HEAD_LL, PROBE_LIN, PROBE_MLP, "test_probe_modcat_f1",
              "test_probe_modcat_mlp_f1")


ANALYSIS_CONFIG_PATH = Path(__file__).resolve().parent / "analysis_config.json"


def check_analysis_config(path: Path = ANALYSIS_CONFIG_PATH) -> Dict[str, Any]:
    """Refuse to analyse when the module constants disagree with the frozen file."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "protocol_version": "p1_v4",
        "alpha": ALPHA,
        "equivalence_margin": DELTA,
        "reference_operator": REFERENCE,
        "generic_nonlinear_operator": GENERIC_NONLINEAR,
    }
    bad = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
    vm = cfg.get("variance_model", {})
    for key, value in (("real_test_train_ratio", REAL_RATIO_PRIMARY),
                       ("real_test_train_ratio_sensitivity", REAL_RATIO_SENSITIVITY)):
        if not np.isclose(float(vm.get(key, np.nan)), value):
            bad[key] = (vm.get(key), value)
    if list(cfg.get("cohorts", {}).get("ranked", [])) != list(RANKED_COHORTS):
        bad["cohorts.ranked"] = (cfg.get("cohorts", {}).get("ranked"), RANKED_COHORTS)
    if bad:
        raise ValueError(f"analysis_config.json disagrees with the analysis constants: {bad}")
    return cfg


# ---- Inference helpers ------------------------------------------------------
def estimate(
    deltas: Sequence[float],
    *,
    ratio: float = 0.0,
    delta: Optional[float] = None,
) -> Dict[str, Any]:
    """Mean, SE, 95% CI, two-sided p; TOST (90% CI) when ``delta`` is given.

    ``ratio = 0`` gives the ordinary paired t (synthetic worlds); ``ratio > 0``
    the Bouckaert-Frank corrected repeated-CV variance ``(1/J + ratio) s^2``.
    """
    arr = np.asarray([d for d in deltas if np.isfinite(d)], dtype=float)
    n = int(arr.size)
    out: Dict[str, Any] = {"n_units": n, "mean": np.nan, "se": np.nan, "df": np.nan,
                           "ci95_lo": np.nan, "ci95_hi": np.nan, "p_two_sided": np.nan,
                           "ci90_lo": np.nan, "ci90_hi": np.nan, "p_tost": np.nan,
                           "test_train_ratio": float(ratio)}
    if n < 2:
        return out
    mean = float(arr.mean())
    se = float(np.sqrt((1.0 / n + float(ratio)) * arr.var(ddof=1)))
    df = n - 1
    out.update({"mean": mean, "se": se, "df": float(df)})
    if se == 0.0:
        out.update({"ci95_lo": mean, "ci95_hi": mean, "ci90_lo": mean, "ci90_hi": mean,
                    "p_two_sided": 0.0 if mean != 0 else 1.0})
        if delta is not None:
            out["p_tost"] = 0.0 if abs(mean) < delta else 1.0
        return out
    t95 = stats.t.ppf(0.975, df)
    t90 = stats.t.ppf(0.95, df)
    out.update({
        "ci95_lo": mean - t95 * se, "ci95_hi": mean + t95 * se,
        "ci90_lo": mean - t90 * se, "ci90_hi": mean + t90 * se,
        "p_two_sided": float(2.0 * stats.t.sf(abs(mean / se), df)),
    })
    if delta is not None:
        p_lower = float(stats.t.sf((mean + delta) / se, df))
        p_upper = float(stats.t.cdf((mean - delta) / se, df))
        out["p_tost"] = max(p_lower, p_upper)
    return out


def _holm_fixed_family(p: pd.Series) -> np.ndarray:
    """Holm over every member; members without a p-value count as p = 1."""
    return np.asarray(holm_adjust(p.fillna(1.0).tolist()), dtype=float)


def add_holm_and_verdicts(
    frame: pd.DataFrame, *, equivalence: bool, family: str,
    higher_is_better: bool = True, n_units_expected: Optional[int] = None,
) -> pd.DataFrame:
    """Holm over one predefined family (every row is a member) and verdicts.

    The caller passes one row per predefined member, including members whose
    results are missing (NaN p). Those keep their place in the family (p = 1)
    and are marked ``not_run``, so missing results never make the correction
    less strict.

    ``n_units_expected`` (20 worlds, or 25 real (partition, fold) units) marks
    members that ran on fewer units than the design has (``units_complete``).
    Their verdicts are still computed, but the family is not complete.
    ``higher_is_better = False`` (log-loss) makes "superior" mean a lower value.
    """
    if frame.empty:
        return frame
    frame = frame.copy()
    ran = frame["p_two_sided"].notna()
    if n_units_expected is None:
        units_ok = ran.copy()
    else:
        units_ok = ran & (frame["n_units"] >= int(n_units_expected))
    frame["family"] = family
    frame["family_size"] = len(frame)
    frame["family_n_run"] = int(ran.sum())
    frame["n_units_expected"] = (np.nan if n_units_expected is None
                                 else int(n_units_expected))
    frame["units_complete"] = units_ok.to_numpy()
    frame["family_complete"] = bool(ran.all() and units_ok.all())
    if not ran.all():
        logger.warning("Family %s incomplete: %d of %d members ran", family,
                       int(ran.sum()), len(frame))
    elif not units_ok.all():
        logger.warning("Family %s incomplete: %d member(s) below %s units", family,
                       int((~units_ok).sum()), n_units_expected)
    frame["better_direction"] = "higher" if higher_is_better else "lower"
    frame["p_holm"] = np.where(ran, _holm_fixed_family(frame["p_two_sided"]), np.nan)
    if equivalence:
        frame["p_tost_holm"] = np.where(ran, _holm_fixed_family(frame["p_tost"]), np.nan)
    frame["verdict"] = [
        verdict(r["mean"], r["p_holm"], r["p_tost_holm"] if equivalence else None,
                higher_is_better=higher_is_better)
        if ok else "not_run"
        for ok, (_, r) in zip(ran, frame.iterrows())
    ]
    return frame


def verdict(mean: float, p_holm: float, p_tost: Optional[float], *,
            higher_is_better: bool = True) -> str:
    """superior / inferior / equivalent / different_within_delta / inconclusive.

    ``p_holm`` and ``p_tost`` are both Holm-adjusted within the family.
    "Superior" means the first arm is better: a higher value, or a lower one
    when ``higher_is_better`` is False (log-loss).
    """
    different = np.isfinite(p_holm) and p_holm < ALPHA
    equivalent = p_tost is not None and np.isfinite(p_tost) and p_tost < ALPHA
    if different and equivalent:
        return "different_within_delta"
    if different:
        better = mean > 0 if higher_is_better else mean < 0
        return "superior" if better else "inferior"
    if equivalent:
        return "equivalent"
    return "inconclusive"


# ---- Loading --------------------------------------------------------------
def read_stage(out_dir: Path, stage: str, tier: str) -> Optional[pd.DataFrame]:
    path = out_dir / stage / tier / "results.csv"
    if not path.is_file():
        parquet = path.with_suffix(".parquet")
        if parquet.is_file():
            return pd.read_parquet(parquet)
        return None
    return pd.read_csv(path)


def synth_wide(df: pd.DataFrame,
               metrics: Sequence[str] = (HEAD_F1, HEAD_LL, PROBE_LIN, PROBE_MLP)
               ) -> pd.DataFrame:
    """One row per (arm, fusion, world, model seed) with metric columns.

    Besides the metrics, each row carries the parsed arm: ``block``, ``regime``,
    ``rho``, ``n``, ``head`` and the sensitivity variants ``lr`` / ``ms``
    (NaN on the main grid).
    """
    df = df[df["metric"].isin([*metrics, "error"])]
    wide = df.pivot_table(
        index=["arm", "fusion", "seed", "model_seed"], columns="metric",
        values="value", aggfunc="first",
    ).reset_index()
    parsed = wide["arm"].map(parse_arm)
    keep = parsed.notna()
    wide, parsed = wide[keep].copy(), parsed[keep]
    for key in ("block", "regime", "rho", "n", "head", "lr", "ms"):
        wide[key] = [p[key] for p in parsed]
    for key in ("lr", "ms"):
        wide[key] = pd.to_numeric(wide[key], errors="coerce")
    return wide


def _paired(wide: pd.DataFrame, a: Mapping[str, Any], b: Mapping[str, Any], metric: str,
            on=("seed",)) -> pd.Series:
    """metric(a) - metric(b) paired on ``on`` (default: world seed).

    Each side must select one fit per pairing unit. A selection that matches
    several (e.g. two model seeds or two learning rates for one world) would
    pair arbitrary fits, so it is refused.
    """
    def sel(spec):
        m = np.ones(len(wide), dtype=bool)
        for k, v in spec.items():
            m &= (wide[k] == v).to_numpy()
        part = wide[m]
        if metric not in part:
            return pd.Series(dtype=float, index=pd.Index([], name=on[0]))
        part = part.set_index(list(on))[metric]
        if part.index.duplicated().any():
            raise ValueError(
                f"Selection {dict(spec)} has several fits per {list(on)}; add the "
                "distinguishing key (block, lr or model seed) to the selection."
            )
        return part
    sa, sb = sel(a), sel(b)
    joined = pd.concat([sa.rename("a"), sb.rename("b")], axis=1, join="inner")
    return joined["a"] - joined["b"]


# ---- Synthetic estimands ----------------------------------------------------
def _n_grid(tier: str) -> Sequence[int]:
    return N_GRID_SMOKE if tier == "smoke" else N_GRID_FULL


def e1_interaction(wide: pd.DataFrame, *, regime: str = "synergistic",
                   metric: str = HEAD_F1, block: str = "main",
                   n_grid: Sequence[int] = N_GRID_FULL,
                   rho_grid: Sequence[float] = (0.0, 0.5),
                   operators: Sequence[str] = E1_OPERATORS,
                   n_units_expected: Optional[int] = None) -> pd.DataFrame:
    main = wide[(wide["block"] == block) & (wide["regime"] == regime)]
    rows = []
    cells = [(rho, n) for rho in rho_grid for n in n_grid]
    for f in operators:
        per_cell = []
        for rho, n in cells:
            base = {"block": block, "regime": regime, "rho": rho, "n": n}
            d_lin = _paired(main, {**base, "fusion": f, "head": "linear"},
                            {**base, "fusion": REFERENCE, "head": "linear"}, metric)
            d_mlp = _paired(main, {**base, "fusion": f, "head": "mlp"},
                            {**base, "fusion": REFERENCE, "head": "mlp"}, metric)
            inter = pd.concat([d_lin.rename("l"), d_mlp.rename("m")], axis=1, join="inner")
            per_cell.append((inter["l"] - inter["m"]).rename(f"rho{rho}_n{n}"))
        grid = pd.concat(per_cell, axis=1)
        # A world enters only when every N x rho cell of the mean is present.
        world_mean = grid.mean(axis=1, skipna=False).dropna()
        rows.append({"estimand": "E1", "fusion": f, "regime": regime, "metric": metric,
                     "aggregation": "mean over N x rho per world",
                     **estimate(world_mean.to_numpy())})
    return add_holm_and_verdicts(pd.DataFrame(rows), equivalence=False,
                                 family=f"E1:{block}:{regime}",
                                 n_units_expected=n_units_expected)


def e1_cells(wide: pd.DataFrame, metric: str = HEAD_F1, block: str = "main") -> pd.DataFrame:
    """Secondary: I_F per (regime, rho, N) cell (descriptive)."""
    main = wide[wide["block"] == block]
    rows = []
    for regime in sorted(main["regime"].unique()):
        sub = main[main["regime"] == regime]
        for rho, n in sorted(set(zip(sub["rho"], sub["n"]))):
            base = {"regime": regime, "rho": rho, "n": n}
            for f in sorted(set(sub["fusion"]) - {REFERENCE}):
                d_lin = _paired(sub, {**base, "fusion": f, "head": "linear"},
                                {**base, "fusion": REFERENCE, "head": "linear"}, metric)
                d_mlp = _paired(sub, {**base, "fusion": f, "head": "mlp"},
                                {**base, "fusion": REFERENCE, "head": "mlp"}, metric)
                j = pd.concat([d_lin.rename("l"), d_mlp.rename("m")], axis=1, join="inner")
                rows.append({"estimand": "E1_cell", "fusion": f, **base, "metric": metric,
                             "mean_delta_linear": float(j["l"].mean()) if len(j) else np.nan,
                             "mean_delta_mlp": float(j["m"].mean()) if len(j) else np.nan,
                             **estimate((j["l"] - j["m"]).to_numpy())})
    return pd.DataFrame(rows)


def e2_specialised_vs_generic(wide: pd.DataFrame, *, regime: str = "synergistic",
                              rho: float = 0.5, metric: str = HEAD_F1,
                              block: str = "main",
                              n_grid: Sequence[int] = N_GRID_FULL,
                              operators: Sequence[str] = E2_OPERATORS,
                              family: Optional[str] = None,
                              n_units_expected: Optional[int] = None) -> pd.DataFrame:
    main = wide[(wide["block"] == block) & (wide["regime"] == regime)
                & (wide["rho"] == rho) & (wide["head"] == "linear")]
    rows = []
    for n in n_grid:
        for f in operators:
            d = _paired(main, {"n": n, "fusion": f}, {"n": n, "fusion": GENERIC_NONLINEAR},
                        metric)
            rows.append({"estimand": "E2", "fusion": f, "reference": GENERIC_NONLINEAR,
                         "regime": regime, "rho": rho, "n": n, "metric": metric,
                         **estimate(d.to_numpy(), delta=DELTA)})
    return add_holm_and_verdicts(pd.DataFrame(rows), equivalence=True,
                                 family=family or f"E2:{block}",
                                 n_units_expected=n_units_expected)


def e3_placement(wide: pd.DataFrame, *, regimes=E3_REGIMES,
                 rho: float = 0.5, block: str = "main",
                 n_grid: Sequence[int] = N_GRID_FULL,
                 family_tag: Optional[str] = None,
                 n_units_expected: Optional[int] = None) -> pd.DataFrame:
    main = wide[(wide["block"] == block) & (wide["rho"] == rho)]
    out = []
    for metric in E3_METRICS:
        rows = []
        for regime in regimes:
            for n in n_grid:
                base = {"regime": regime, "n": n}
                d = _paired(main, {**base, "fusion": GENERIC_NONLINEAR, "head": "linear"},
                            {**base, "fusion": REFERENCE, "head": "mlp"}, metric)
                rows.append({"estimand": "E3", "contrast": "A(concat_mlp+linear)-B(concat+mlp)",
                             "regime": regime, "rho": rho, "n": n, "metric": metric,
                             **estimate(d.to_numpy(),
                                        delta=DELTA if metric == HEAD_F1 else None)})
        out.append(add_holm_and_verdicts(pd.DataFrame(rows),
                                         equivalence=(metric == HEAD_F1),
                                         family=f"E3:{family_tag or block}:{metric}",
                                         higher_is_better=metric not in LOWER_IS_BETTER,
                                         n_units_expected=n_units_expected))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---- Real-data estimands ----------------------------------------------------
def _fold_values(df: pd.DataFrame, *, arm: str, fusion: str, metric: str,
                 cohort: Optional[str] = None) -> pd.Series:
    m = (df["arm"] == arm) & (df["fusion"] == fusion) & (df["metric"] == metric)
    if cohort is not None:
        m &= df["cohort"] == cohort
    sub = df[m]
    return sub.set_index(["cohort", "seed", "fold"])["value"]


def real_contrast(df: pd.DataFrame, *, arm_a: str, fusion_a: str, arm_b: str,
                  fusion_b: str, cohorts: Sequence[str], metric: str = HEAD_F1,
                  ratio: float = REAL_RATIO_PRIMARY, pooled_delta: bool = True
                  ) -> List[Dict[str, Any]]:
    """Per cohort and pooled (mean over cohorts per (partition, fold))."""
    a = _fold_values(df, arm=arm_a, fusion=fusion_a, metric=metric)
    b = _fold_values(df, arm=arm_b, fusion=fusion_b, metric=metric)
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    j["d"] = j["a"] - j["b"]
    rows = []
    present = set(j.index.get_level_values("cohort")) if len(j) else set()
    for c in cohorts:
        d = j.xs(c, level="cohort")["d"].to_numpy() if c in present else []
        rows.append({"cohort": c, **estimate(d, ratio=ratio)})
    # Pooled = cohort-averaged delta per (partition, fold); needs every cohort.
    pooled: Sequence[float] = []
    if present >= set(cohorts):
        pooled = j["d"].unstack("cohort")[list(cohorts)].mean(
            axis=1, skipna=False).dropna().to_numpy()
    rows.append({"cohort": "pooled", **estimate(
        pooled, ratio=ratio, delta=DELTA if pooled_delta else None)})
    return rows


def e4_real_head(subtype: pd.DataFrame, ratio: float = REAL_RATIO_PRIMARY,
                 n_units_expected: Optional[int] = None) -> pd.DataFrame:
    rows = real_contrast(subtype, arm_a="all_patients_mlp_head", fusion_a=REFERENCE,
                         arm_b="all_patients", fusion_b=REFERENCE,
                         cohorts=RANKED_COHORTS, ratio=ratio)
    frame = pd.DataFrame([{"estimand": "E4", "contrast": "concat mlp - linear", **r}
                          for r in rows])
    if frame.empty:
        return frame
    # One contrast per cohort: each row is its own family of size 1.
    return pd.concat(
        [add_holm_and_verdicts(frame[frame["cohort"] == c], equivalence=(c == "pooled"),
                               family=f"E4:{c}", n_units_expected=n_units_expected)
         for c in frame["cohort"].unique()],
        ignore_index=True,
    )


def e5_operators(df: pd.DataFrame, *, arm: str, label: str,
                 cohorts: Sequence[str] = RANKED_COHORTS,
                 fusions: Sequence[str] = E1_OPERATORS,
                 ratio: float = REAL_RATIO_PRIMARY,
                 n_units_expected: Optional[int] = None) -> pd.DataFrame:
    rows = []
    for f in fusions:
        for r in real_contrast(df, arm_a=arm, fusion_a=f, arm_b=arm, fusion_b=REFERENCE,
                               cohorts=cohorts, ratio=ratio):
            rows.append({"estimand": "E5", "set": label, "arm": arm, "fusion": f, **r})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    parts = []
    for cohort, grp in frame.groupby("cohort", sort=False):
        parts.append(add_holm_and_verdicts(grp, equivalence=(cohort == "pooled"),
                                           family=f"E5:{label}:{cohort}",
                                           n_units_expected=n_units_expected))
    return pd.concat(parts, ignore_index=True)


def _single_assay(arm: str) -> str:
    """``single_<assay>_head<head>`` (or ``single_<assay>``) -> ``<assay>``."""
    return str(arm).split("single_", 1)[1].split("_head", 1)[0]


def mech_floors(mech: pd.DataFrame, ratio: float = REAL_RATIO_PRIMARY) -> pd.DataFrame:
    """Full - best single (all assays) and excl - best remaining single.

    The best single assay is chosen per (cohort, partition, fold) on validation
    macro-F1 (``val_head_f1``), then scored on its test macro-F1.
    """
    from experiments.benchmark.real import excluded_layers

    rows = []
    single = mech[mech["arm"].str.startswith("single_") & (mech["fusion"] == REFERENCE)]
    val = single[single["metric"] == "val_head_f1"].set_index(
        ["cohort", "seed", "fold", "arm"])["value"]
    test = single[single["metric"] == HEAD_F1].set_index(
        ["cohort", "seed", "fold", "arm"])["value"]
    for cohort in sorted(mech["cohort"].unique()):
        for label, multi_arm, allowed in (
            ("full_vs_best_single", "full_headlinear", None),
            ("excl_vs_best_remaining_single", "excl_headlinear", excluded_layers(cohort)),
        ):
            if label.startswith("excl") and not allowed:
                continue
            multi = mech[(mech["arm"] == multi_arm) & (mech["cohort"] == cohort)
                         & (mech["metric"] == HEAD_F1)]
            for fusion in sorted(multi["fusion"].unique()):
                deltas = []
                for (seed, fold), mval in multi[multi["fusion"] == fusion].set_index(
                        ["seed", "fold"])["value"].items():
                    try:
                        v = val.xs((cohort, seed, fold), level=("cohort", "seed", "fold"))
                    except KeyError:
                        continue
                    if allowed is not None:
                        v = v[[a for a in v.index if _single_assay(a) in allowed]]
                    if v.empty:
                        continue
                    best = v.idxmax()
                    deltas.append(mval - test.loc[(cohort, seed, fold, best)])
                rows.append({"estimand": "floor", "comparison": label, "cohort": cohort,
                             "fusion": fusion, **estimate(deltas, ratio=ratio)})
    return pd.DataFrame(rows)


# ---- Sensitivity blocks (secondary; estimates and 95% CIs, no verdicts) -----
_FIT_KEYS = ["fusion", "head", "seed", "regime", "rho", "n"]


def _condition_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """One fit per (fusion, head, world, regime, rho, N): what _paired needs."""
    frame = frame.copy()
    frame["block"] = "cond"
    return frame


def _contrast_rows(frame: pd.DataFrame, *, label: str,
                   placement: bool = True) -> List[Dict[str, Any]]:
    """Cell-level contrasts of one sensitivity condition, paired by world.

    - ``op_vs_concat``: F - concat, same head (head F1 and linear probe);
    - ``interaction``: I_F = Δ(linear head) - Δ(MLP head) (head F1);
    - ``op_vs_concat_mlp``: F - concat_mlp, linear head (head F1), as in E2;
    - ``placement``: A (concat_mlp + linear) - B (concat + MLP head), E3 metrics.
    """
    rows: List[Dict[str, Any]] = []
    fusions = set(frame["fusion"])
    for (regime, rho, n), cell in frame.groupby(["regime", "rho", "n"]):
        base = {"block": "cond", "regime": regime, "rho": rho, "n": n}
        info = {"condition": label, "regime": regime, "rho": rho, "n": n}
        others = sorted(fusions - {REFERENCE})
        if REFERENCE in fusions:
            for head in sorted(set(cell["head"])):
                for f in others:
                    for metric in (HEAD_F1, PROBE_LIN):
                        d = _paired(cell, {**base, "fusion": f, "head": head},
                                    {**base, "fusion": REFERENCE, "head": head}, metric)
                        if len(d):
                            rows.append({**info, "contrast": "op_vs_concat", "fusion": f,
                                         "head": head, "metric": metric,
                                         **estimate(d.to_numpy())})
            for f in others:
                lin = _paired(cell, {**base, "fusion": f, "head": "linear"},
                              {**base, "fusion": REFERENCE, "head": "linear"}, HEAD_F1)
                mlp = _paired(cell, {**base, "fusion": f, "head": "mlp"},
                              {**base, "fusion": REFERENCE, "head": "mlp"}, HEAD_F1)
                j = pd.concat([lin.rename("l"), mlp.rename("m")], axis=1, join="inner")
                if len(j):
                    rows.append({**info, "contrast": "interaction", "fusion": f,
                                 "head": "both", "metric": HEAD_F1,
                                 **estimate((j["l"] - j["m"]).to_numpy())})
        if GENERIC_NONLINEAR in fusions:
            for f in sorted(fusions - {REFERENCE, GENERIC_NONLINEAR}):
                d = _paired(cell, {**base, "fusion": f, "head": "linear"},
                            {**base, "fusion": GENERIC_NONLINEAR, "head": "linear"}, HEAD_F1)
                if len(d):
                    rows.append({**info, "contrast": "op_vs_concat_mlp", "fusion": f,
                                 "head": "linear", "metric": HEAD_F1,
                                 **estimate(d.to_numpy())})
        if placement and {REFERENCE, GENERIC_NONLINEAR} <= fusions:
            for metric in E3_METRICS:
                d = _paired(cell, {**base, "fusion": GENERIC_NONLINEAR, "head": "linear"},
                            {**base, "fusion": REFERENCE, "head": "mlp"}, metric)
                if len(d):
                    rows.append({**info, "contrast": "placement",
                                 "fusion": f"{GENERIC_NONLINEAR}+linear - {REFERENCE}+mlp",
                                 "head": "both", "metric": metric,
                                 "better_direction": ("lower" if metric in LOWER_IS_BETTER
                                                      else "higher"),
                                 **estimate(d.to_numpy())})
    return rows


def sensitivity_table(wide: pd.DataFrame) -> pd.DataFrame:
    """The ``init``, ``lr``, ``sup`` and ``noemb`` blocks next to the main grid.

    Each condition gets the same cell-level contrasts as the main block on its
    own cells (paired by world). ``main_mean`` is the main-block value of the
    same contrast and cell, and ``shift`` the difference. Model-initialisation
    also gets ``init_seed_mean``: per world, the mean over model seeds 42 (main
    block), 43 and 44, only for worlds with all three.
    """
    cols = _FIT_KEYS + [m for m in E3_METRICS if m in wide]
    main = wide[(wide["block"] == "main") & (wide["rho"] == SENS_RHO)][cols]
    conditions: Dict[str, pd.DataFrame] = {}
    init = wide[wide["block"] == "init"]
    for ms in INIT_EXTRA_MODEL_SEEDS:
        sub = init[init["ms"] == ms]
        if not sub.empty:
            conditions[f"init_ms{ms}"] = sub[cols]
    if not init.empty:
        stacked = pd.concat([main[main["n"] == SENS_N], init[cols]], ignore_index=True)
        grp = stacked.groupby(_FIT_KEYS)
        mean = grp.mean(numeric_only=True)
        complete = grp.size() == 1 + len(INIT_EXTRA_MODEL_SEEDS)
        conditions["init_seed_mean"] = mean[complete].reset_index()
    lr_block = wide[wide["block"] == "lr"]
    for lr in LR_SENS_VALUES:
        sub = lr_block[np.isclose(lr_block["lr"].astype(float), lr)]
        if not sub.empty:
            conditions[f"lr{lr:g}"] = sub[cols]
    sup = wide[wide["block"] == "sup"]
    if not sup.empty:
        conditions["sup"] = sup[cols]
    noemb = wide[wide["block"] == "noemb"]
    rows: List[Dict[str, Any]] = []
    if not noemb.empty:
        # concat has no type embeddings, so its main-block fits are the reference.
        cells = noemb[["regime", "n"]].drop_duplicates()
        ref = main[main["fusion"] == REFERENCE].merge(cells, on=["regime", "n"])
        conditions["noemb"] = pd.concat([noemb[cols], ref], ignore_index=True)
        for (regime, n, head, f), g in noemb.groupby(["regime", "n", "head", "fusion"]):
            with_emb = main[(main["regime"] == regime) & (main["n"] == n)
                            & (main["head"] == head) & (main["fusion"] == f)]
            for metric in (HEAD_F1, PROBE_LIN):
                j = pd.concat([g.set_index("seed")[metric].rename("a"),
                               with_emb.set_index("seed")[metric].rename("b")],
                              axis=1, join="inner")
                rows.append({"condition": "noemb", "contrast": "noemb_vs_emb",
                             "regime": regime, "rho": SENS_RHO, "n": n, "fusion": f,
                             "head": head, "metric": metric,
                             **estimate((j["a"] - j["b"]).to_numpy())})
    for label, frame in conditions.items():
        rows += _contrast_rows(_condition_frame(frame), label=label,
                               placement=(label != "noemb"))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    ref_rows = pd.DataFrame(_contrast_rows(_condition_frame(main), label="main"))
    if not ref_rows.empty:
        key = ["contrast", "fusion", "regime", "rho", "n", "head", "metric"]
        ref_rows = ref_rows[key + ["mean"]].rename(columns={"mean": "main_mean"})
        out = out.merge(ref_rows, on=key, how="left")
        out["shift"] = out["mean"] - out["main_mean"]
    return out


# ---- A1 product-argmax diagnostic (descriptive) -----------------------------
def a1_table(diag: pd.DataFrame) -> pd.DataFrame:
    """Mean over the diagnostic worlds per (arm, operator or reference, metric), 95% t-CI.

    Arms A-F vary the objective; ``diag_ref`` rows are the
    classical references on raw features and on the true generating factors.
    ``test_probe_modcat_*`` probe the concatenated per-modality posterior
    means, so comparing them with the probes on ``z`` locates where task
    information becomes inaccessible.
    """
    rows = []
    sub = diag[diag["metric"].isin(A1_METRICS)]
    for (arm, fusion, metric), g in sub.groupby(["arm", "fusion", "metric"]):
        vals = g.drop_duplicates("seed")["value"].to_numpy(dtype=float)
        rows.append({"estimand": "A1", "arm": arm, "fusion": fusion, "metric": metric,
                     "n_worlds": int(np.isfinite(vals).sum()), **estimate(vals)})
    return pd.DataFrame(rows)


# ---- Real-data descriptive tables -------------------------------------------
def real_e3(tables: Mapping[str, Optional[pd.DataFrame]]) -> pd.DataFrame:
    """Placement A - B on real data, every E3 metric; estimates and CIs only."""
    specs = (
        ("R-main", "subtype", "all_patients", "all_patients_mlp_head", RANKED_COHORTS),
        ("R-mech full", "real_mech", "full_headlinear", "full_headmlp", RANKED_COHORTS),
        ("R-mech excl", "real_mech", "excl_headlinear", "excl_headmlp", EXCL_COHORTS),
    )
    rows = []
    for label, stage, arm_a, arm_b, cohorts in specs:
        df = tables.get(stage)
        if df is None or df.empty:
            continue
        for metric in E3_METRICS:
            for r in real_contrast(df, arm_a=arm_a, fusion_a=GENERIC_NONLINEAR,
                                   arm_b=arm_b, fusion_b=REFERENCE, cohorts=cohorts,
                                   metric=metric, pooled_delta=False):
                rows.append({"estimand": "E3_real", "set": label, "metric": metric,
                             "better_direction": ("lower" if metric in LOWER_IS_BETTER
                                                  else "higher"), **r})
    return pd.DataFrame(rows)


def real_absolute(tables: Mapping[str, Optional[pd.DataFrame]]) -> pd.DataFrame:
    """Mean test macro-F1 per (arm set, cohort, operator) over the 25 units."""
    specs = (
        ("R-main linear", "subtype", "all_patients"),
        ("R-main MLP head", "subtype", "all_patients_mlp_head"),
        ("R-mech full linear", "real_mech", "full_headlinear"),
        ("R-mech full MLP head", "real_mech", "full_headmlp"),
        ("R-mech excl linear", "real_mech", "excl_headlinear"),
        ("R-mech excl MLP head", "real_mech", "excl_headmlp"),
        ("R-sup linear", "subtype_sup", "sup_headlinear"),
    )
    parts = []
    for label, stage, arm in specs:
        df = tables.get(stage)
        if df is None or df.empty:
            continue
        sub = df[(df["arm"] == arm) & (df["metric"] == HEAD_F1)]
        g = sub.groupby(["cohort", "fusion"])["value"]
        parts.append(pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n_units": g.size()})
                     .reset_index().assign(set=label, arm=arm))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def tier2_table(external: pd.DataFrame) -> pd.DataFrame:
    """Tier-2 references: mean test macro-F1 per (reference, cohort). Never ranked."""
    sub = external[(external["arm"] != "tier2") & (external["metric"] == HEAD_F1)]
    g = sub.groupby(["arm", "cohort"])["value"]
    return pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n_units": g.size()}).reset_index()


def tier2_stages(out_dir: Path, tier: str) -> Dict[str, pd.DataFrame]:
    """Raw external-reference results of every completed stage."""
    def stamped(stage: str) -> Optional[pd.DataFrame]:
        if not completion_stamp_path(Path(out_dir) / stage / tier).is_file():
            return None
        df = read_stage(out_dir, stage, tier)
        return None if df is None or df.empty else df

    out: Dict[str, pd.DataFrame] = {}
    for name, stage in (("tier2", "external"), ("tier2_cc", "external_cc"),
                        ("tier2_sens", "external_sens"), ("tier2_sens_cc", "external_sens_cc")):
        df = stamped(stage)
        if df is not None:
            out[name] = df
    return out


def tier2_sens_delta(sens: pd.DataFrame, declared: pd.DataFrame,
                     ratio: float = REAL_RATIO_PRIMARY) -> pd.DataFrame:
    """Wide-grid minus declared-grid test macro-F1, paired per (cohort, partition, fold).

    Descriptive only (the sensitivity is never ranked): mean, SD and the corrected
    95% CI over the 25 units, per reference and cohort.
    """
    def units(df: pd.DataFrame) -> pd.Series:
        sub = df[(df["arm"] != "tier2") & (df["metric"] == HEAD_F1)]
        return sub.groupby(["arm", "cohort", "seed", "fold"])["value"].first()

    paired = pd.concat([units(sens).rename("s"), units(declared).rename("d")],
                       axis=1, join="inner").dropna()
    rows = []
    for (arm, cohort), g in paired.groupby(level=["arm", "cohort"]):
        diff = (g["s"] - g["d"]).to_numpy(dtype=float)
        rows.append({"estimand": "tier2_sens", "ranked": False, "arm": arm,
                     "cohort": cohort, "declared_mean": float(g["d"].mean()),
                     "sens_mean": float(g["s"].mean()),
                     "n_changed": int((np.abs(diff) > 1e-12).sum()),
                     **estimate(diff, ratio=ratio)})
    return pd.DataFrame(rows)


def tier2_tables(out_dir: Path, tier: str) -> Dict[str, pd.DataFrame]:
    """External-reference tables, plus the paired penalty-grid sensitivity deltas."""
    stages = tier2_stages(out_dir, tier)
    out = {name: tier2_table(df) for name, df in stages.items()}
    for sens, declared in (("tier2_sens", "tier2"), ("tier2_sens_cc", "tier2_cc")):
        if sens in stages and declared in stages:
            out[f"{sens}_delta"] = tier2_sens_delta(stages[sens], stages[declared])
    return out


# ---- Driver -----------------------------------------------------------------
def analyze(out_dir: Path, tier: str, *, block: str = "main",
            secondary: bool = True) -> Dict[str, pd.DataFrame]:
    check_analysis_config()
    full = tier == "full" and block == "main"
    n_worlds = N_WORLDS_FULL if full else None
    n_real = N_REAL_UNITS_FULL if tier == "full" else None
    tables: Dict[str, pd.DataFrame] = {}
    synth = read_stage(out_dir, "synth_worlds", tier)
    if synth is not None and not synth.empty:
        wide = synth_wide(synth)
        grid = _n_grid(tier)
        tables["E1"] = e1_interaction(wide, block=block, n_grid=grid,
                                      n_units_expected=n_worlds)
        tables["E1_cells"] = e1_cells(wide, block=block)
        tables["E2"] = e2_specialised_vs_generic(wide, block=block, n_grid=grid,
                                                 n_units_expected=n_worlds)
        tables["E3"] = e3_placement(wide, block=block, n_grid=grid,
                                    n_units_expected=n_worlds)
        if block == "main":
            tables["sensitivity"] = sensitivity_table(wide)
    diag = read_stage(out_dir, "synth_diag", tier)
    if diag is not None and not diag.empty:
        tables["A1"] = a1_table(diag)
    subtype = read_stage(out_dir, "subtype", tier)
    if subtype is not None and not subtype.empty:
        tables["E4"] = e4_real_head(subtype, n_units_expected=n_real)
        tables["E4_ratio_sensitivity"] = e4_real_head(
            subtype, ratio=REAL_RATIO_SENSITIVITY, n_units_expected=n_real)
        tables["E5_main"] = e5_operators(subtype, arm="all_patients", label="R-main",
                                         n_units_expected=n_real)
    mech = read_stage(out_dir, "real_mech", tier)
    if mech is not None and not mech.empty:
        tables["E5_mech_full"] = e5_operators(mech, arm="full_headlinear",
                                              label="R-mech full", n_units_expected=n_real)
        tables["E5_mech_excl"] = e5_operators(
            mech, arm="excl_headlinear", label="R-mech excl", cohorts=EXCL_COHORTS,
            n_units_expected=n_real)
        tables["floors"] = mech_floors(mech)
    sup = read_stage(out_dir, "subtype_sup", tier)
    if sup is not None and not sup.empty:
        tables["E5_sup"] = e5_operators(sup, arm="sup_headlinear", label="R-sup",
                                        fusions=SUP_OPERATORS, n_units_expected=n_real)
    real = {"subtype": subtype, "real_mech": mech, "subtype_sup": sup}
    if any(v is not None and not v.empty for v in real.values()):
        tables["E3_real"] = real_e3(real)
        tables["real_absolute"] = real_absolute(real)
    tables.update(tier2_tables(out_dir, tier))
    if secondary:
        from experiments.benchmark import report

        tables.update(report.build(out_dir, tier, block=block))
    return tables


def _markdown_table(frame: pd.DataFrame) -> str:
    """Pipe table without the optional ``tabulate`` dependency."""
    cols = [str(c) for c in frame.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        out.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(out)


# Tables whose families feed the "incomplete families" lines of SUMMARY.md.
PRIMARY_SUMMARY_TABLES = ("E1", "E1_cells", "E2", "E3", "E4", "E4_ratio_sensitivity",
                          "E5_main", "E5_mech_full", "E5_mech_excl", "floors", "E3_real",
                          "E5_sup")


def write_tables(tables: Mapping[str, pd.DataFrame], dest: Path, *,
                 block: str = "main") -> None:
    dest.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name, frame in tables.items():
        frame.to_csv(dest / f"{name}.csv", index=False)
        payload[name] = json.loads(frame.to_json(orient="records"))
    (dest / "estimands.json").write_text(json.dumps(payload, indent=1))
    lines = ["# Estimands", ""]
    not_run, short = set(), set()
    for name, frame in tables.items():
        if name not in PRIMARY_SUMMARY_TABLES or "family_complete" not in frame:
            continue
        bad = frame[~frame["family_complete"].astype(bool)]
        for fam, grp in bad.groupby("family"):
            if (grp["verdict"] == "not_run").any():
                not_run.add(fam)
            else:
                short.add(fam)
    if not_run:
        lines += ["**Families with members not run** (kept at p = 1, verdict "
                  "`not_run`): " + ", ".join(f"`{f}`" for f in sorted(not_run)), ""]
    if short:
        lines += ["**Families with members on fewer units than the design** "
                  "(`n_units` < `n_units_expected`; verdicts are provisional): "
                  + ", ".join(f"`{f}`" for f in sorted(short)), ""]
    lines += ["Verdicts read in `better_direction`: for log-loss, \"superior\" means a "
              "lower value for the first arm.", ""]
    for name in ("E1", "E2", "E3", "E4", "E5_main"):
        frame = tables.get(name)
        if frame is None or frame.empty:
            continue
        cols = [c for c in ("fusion", "cohort", "regime", "n", "metric", "mean",
                            "ci95_lo", "ci95_hi", "n_units", "n_units_expected",
                            "p_holm", "p_tost_holm", "better_direction", "verdict",
                            "family_complete") if c in frame]
        lines += [f"## {name}", "", _markdown_table(frame[cols].round(4)), ""]
    from experiments.benchmark import report

    lines += report.summary_lines(tables, block=block)
    (dest / "SUMMARY.md").write_text("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tier", default="full")
    p.add_argument("--dest", type=Path, default=None)
    args = p.parse_args(argv)
    tables = analyze(args.out_dir, args.tier)
    dest = args.dest or (args.out_dir / "analysis" / args.tier)
    write_tables(tables, dest)
    logger.info("Wrote %d tables to %s", len(tables), dest)
    print(f"wrote {len(tables)} tables to {dest}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
