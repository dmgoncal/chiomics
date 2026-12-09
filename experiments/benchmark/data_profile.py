#!/usr/bin/env python3
"""Data-profile tables (assays, samples, complete cases) as LaTeX plus a JSON sidecar.

  python -m experiments.benchmark.data_profile --out <FILE.tex>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from chiomics.common.constants import PANCAN_CACHE_DIR, PANCAN_DIR, package_root
from chiomics.data.pancan import (
    cohort_sample_ids,
    load_pancan_omic,
    normalize_barcode,
    omic_file_path,
    open_pancan_text,
    read_matrix_header,
)
from chiomics.data.subtypes import COHORT_MODALITIES, FUSION_BENCHMARK_COHORTS

SIX_ASSAYS: Tuple[str, ...] = COHORT_MODALITIES["brca"]

logger = logging.getLogger(__name__)

DEFAULT_OUT = Path(package_root) / "outputs" / "tables" / "data_profile.tex"

# Display names and UCSC Xena Pan-Cancer Atlas provenance.
# Sample counts below are expected header widths (samples only); the script
# still measures the on-disk header and warns on mismatch.
ASSAY_CATALOGUE: Dict[str, Dict[str, str]] = {
    "rnaseq": {
        "label": "RNA-seq",
        "file_key": "rnaseq",
        "xena": "Batch effects normalized mRNA (Pan-Cancer Atlas Hub)",
        "encoding": "Continuous gene-level expression (batch-normalized)",
        "preprocess": "Variance filter + top-$k$ + $z$-score",
        "recon": "Masked MSE",
    },
    "scnv": {
        "label": "Copy number",
        "file_key": "cnv",
        "xena": (
            "Tumor gene-level copy number "
            "(delete germline CNV, SNP6, Pan-Cancer Atlas Hub)"
        ),
        "encoding": (
            "Continuous gene-level copy ratio "
            "(not GISTIC2 thresholded $\\{-2,\\ldots,2\\}$)"
        ),
        "preprocess": "Variance filter + top-$k$ + $z$-score",
        "recon": "Masked MSE",
    },
    "methylation": {
        "label": "Methylation",
        "file_key": "methylation",
        "xena": "DNA methylation (Methylation450K, Pan-Cancer Atlas Hub)",
        "encoding": "Continuous Illumina 450K $\\beta$-values",
        "preprocess": "Variance filter + top-$k$ + $z$-score",
        "recon": "Masked MSE",
    },
    "mutation": {
        "label": "Mutation",
        "file_key": "mutation",
        "xena": "Gene-level non-silent mutation (MC3, Pan-Cancer Atlas Hub)",
        "encoding": "Binary gene-level indicator (1 = non-silent, 0 = WT)",
        "preprocess": "Rate $\\geq 1\\%$ then count top-$k$ (no $z$-score)",
        "recon": "Masked focal BCE",
    },
    "mirna": {
        "label": "microRNA",
        "file_key": "mirna",
        "xena": "Batch effects normalized miRNA (Pan-Cancer Atlas Hub)",
        "encoding": "Continuous mature-strand expression (batch-normalized)",
        "preprocess": "Variance filter + top-$k$ + $z$-score",
        "recon": "Masked MSE",
    },
    "rppa": {
        "label": "RPPA",
        "file_key": "rppa",
        "xena": "RPPA (Pan-Cancer Atlas Hub)",
        "encoding": "Continuous protein abundance (array log-ratio scale)",
        "preprocess": "Variance filter + top-$k$ + $z$-score",
        "recon": "Masked MSE",
    },
}

EXPECTED_HUB_SAMPLES: Dict[str, int] = {
    "rnaseq": 11069,
    "cnv": 10873,
    "methylation": 9664,
    "mutation": 9104,
    "mirna": 10824,
    "rppa": 7754,
}

COHORT_DISPLAY: Dict[str, str] = {
    "brca": "BRCA",
    "ucec": "UCEC",
    "lgg": "LGG",
    "stad": "STAD",
    "sarc": "SARC",
}

VALUE_SUBSAMPLE = 500_000
RNG_SEED = 0


@dataclass
class AssayGlobalProfile:
    key: str
    label: str
    file_name: str
    xena: str
    encoding: str
    preprocess: str
    recon: str
    n_features: int
    n_samples_hub: int
    value_summary: str
    value_stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CohortAssayCoverage:
    cohort: str
    omic: str
    n_samples: int
    n_features: int


@dataclass
class CohortCoverage:
    cohort: str
    per_assay: Dict[str, CohortAssayCoverage]
    n_complete_case: int
    n_primary_whitelist: int


def _latex_escape_plain(text: str) -> str:
    """Escape LaTeX specials in plain (non-math) table cells."""
    out = text.replace("\\", "\\textbackslash{}")
    for ch, repl in (
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ):
        out = out.replace(ch, repl)
    return out


def _fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def count_matrix_features(path: Path) -> int:
    """Count feature rows (lines after header) without loading values."""
    n = 0
    with open_pancan_text(path) as handle:
        handle.readline()
        for line in handle:
            if not line or line == "\n":
                continue
            # Skip empty feature names.
            if line[0] in "\t\n\r":
                continue
            n += 1
    return n


def hub_sample_count(path: Path) -> int:
    header = read_matrix_header(path)
    if len(header) <= 1:
        return 0
    return len(header) - 1


def _subsample_values(arr: np.ndarray, max_n: int, rng: np.random.Generator) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float64).ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return finite
    if finite.size <= max_n:
        return finite
    idx = rng.choice(finite.size, size=max_n, replace=False)
    return finite[idx]


def summarize_continuous(vals: np.ndarray) -> Tuple[str, Dict[str, float]]:
    if vals.size == 0:
        return "n/a", {}
    qs = np.percentile(vals, [1, 50, 99])
    stats = {
        "min": float(np.min(vals)),
        "p01": float(qs[0]),
        "median": float(qs[1]),
        "p99": float(qs[2]),
        "max": float(np.max(vals)),
        "n_subsample": int(vals.size),
    }
    text = (
        f"[{stats['p01']:.3g}, {stats['median']:.3g}, {stats['p99']:.3g}]"
        f" (p01/med/p99)"
    )
    return text, stats


def summarize_mutation(vals: np.ndarray) -> Tuple[str, Dict[str, float]]:
    if vals.size == 0:
        return "n/a", {}
    pos = float(np.sum(vals > 0.5))
    neg = float(np.sum(vals <= 0.5))
    total = max(pos + neg, 1.0)
    prev = pos / total
    stats = {
        "prevalence": prev,
        "n_pos": pos,
        "n_neg": neg,
        "n_subsample": int(vals.size),
    }
    text = f"prevalence={prev:.4f} (fraction 1)"
    return text, stats


def profile_assays(
    cohorts: Sequence[str],
    *,
    data_dir: Path,
    cache_root: Path,
    force: bool = False,
) -> Tuple[List[AssayGlobalProfile], List[CohortCoverage], Dict[str, Any]]:
    rng = np.random.default_rng(RNG_SEED)
    assay_globals: List[AssayGlobalProfile] = []
    cohort_rows: List[CohortCoverage] = []
    pooled_values: Dict[str, List[np.ndarray]] = {k: [] for k in SIX_ASSAYS}

    # Per-cohort loads (builds caches as needed).
    for cohort in cohorts:
        whitelist = list(cohort_sample_ids(cohort, data_dir=data_dir))
        logger.info(
            "Profiling cohort=%s whitelist_primary=%d", cohort, len(whitelist)
        )
        per_assay: Dict[str, CohortAssayCoverage] = {}
        index_sets: Dict[str, set] = {}
        for omic in SIX_ASSAYS:
            df = load_pancan_omic(
                cohort,
                omic,
                sample_ids=whitelist,
                data_dir=data_dir,
                cache_root=cache_root,
                force=force,
            )
            # Ensure barcodes are normalized for intersection.
            idx = pd.Index([normalize_barcode(s) for s in df.index])
            df = df.copy()
            df.index = idx
            per_assay[omic] = CohortAssayCoverage(
                cohort=cohort,
                omic=omic,
                n_samples=int(df.shape[0]),
                n_features=int(df.shape[1]),
            )
            index_sets[omic] = set(df.index.astype(str))
            vals = _subsample_values(df.to_numpy(), VALUE_SUBSAMPLE // max(len(cohorts), 1), rng)
            if vals.size:
                pooled_values[omic].append(vals)
            logger.info(
                "  %s/%s -> %d samples x %d features",
                cohort,
                omic,
                df.shape[0],
                df.shape[1],
            )

        if index_sets:
            inter = set.intersection(*index_sets.values())
        else:
            inter = set()
        cohort_rows.append(
            CohortCoverage(
                cohort=cohort,
                per_assay=per_assay,
                n_complete_case=len(inter),
                n_primary_whitelist=len(whitelist),
            )
        )

    # Global hub dimensions + pooled value summaries.
    for omic in SIX_ASSAYS:
        meta = ASSAY_CATALOGUE[omic]
        file_key = meta["file_key"]
        path = omic_file_path("cnv" if omic == "scnv" else omic, data_dir)
        n_hub = hub_sample_count(path)
        expected = EXPECTED_HUB_SAMPLES.get(file_key)
        if expected is not None and n_hub != expected:
            logger.warning(
                "Hub sample count for %s is %d (catalogue expected %d)",
                path.name,
                n_hub,
                expected,
            )
        # Prefer cohort-loaded feature width (consistent across cohorts).
        n_feat = cohort_rows[0].per_assay[omic].n_features if cohort_rows else 0
        if n_feat <= 0:
            n_feat = count_matrix_features(path)

        pooled = (
            np.concatenate(pooled_values[omic])
            if pooled_values[omic]
            else np.array([], dtype=np.float64)
        )
        if pooled.size > VALUE_SUBSAMPLE:
            pooled = _subsample_values(pooled, VALUE_SUBSAMPLE, rng)
        if omic == "mutation":
            summary, stats = summarize_mutation(pooled)
        else:
            summary, stats = summarize_continuous(pooled)

        assay_globals.append(
            AssayGlobalProfile(
                key=omic,
                label=meta["label"],
                file_name=path.name,
                xena=meta["xena"],
                encoding=meta["encoding"],
                preprocess=meta["preprocess"],
                recon=meta["recon"],
                n_features=int(n_feat),
                n_samples_hub=int(n_hub),
                value_summary=summary,
                value_stats=stats,
            )
        )

    sidecar = {
        "cohorts": list(cohorts),
        "assays": [asdict(a) for a in assay_globals],
        "coverage": [
            {
                "cohort": c.cohort,
                "n_primary_whitelist": c.n_primary_whitelist,
                "n_complete_case": c.n_complete_case,
                "per_assay": {k: asdict(v) for k, v in c.per_assay.items()},
            }
            for c in cohort_rows
        ],
    }
    return assay_globals, cohort_rows, sidecar


def render_latex(
    assays: Sequence[AssayGlobalProfile],
    coverage: Sequence[CohortCoverage],
) -> str:
    lines: List[str] = []
    lines.append("% Auto-generated by benchmark.data_profile")
    lines.append("% Do not edit by hand; regenerate after cohort or matrix changes.")
    lines.append("")

    # ---- Table A: assay catalogue ----
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append(
        "\\caption{UCSC Xena Pan-Cancer Atlas assay catalogue. "
        "Feature and sample counts are the matrix dimensions before "
        "fold-wise feature selection (Section~\\ref{sec:cohorts}). "
        "Value summaries are computed on a subsample of primary-tumour "
        "entries across the cohorts.}"
    )
    lines.append("\\label{tab:assay-catalogue}")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append("\\begin{tabular}{p{1.7cm}p{4.0cm}p{3.4cm}rr}")
    lines.append("\\toprule")
    lines.append(
        "Assay & Xena resource & Encoding & Feat. & Samples \\\\"
    )
    lines.append("\\midrule")
    for a in assays:
        # encoding already contains LaTeX math; do not escape $ / \{ from catalogue.
        lines.append(
            f"{_latex_escape_plain(a.label)} & "
            f"{_latex_escape_plain(a.xena)} & "
            f"{a.encoding} & "
            f"{_fmt_int(a.n_features)} & "
            f"{_fmt_int(a.n_samples_hub)} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")

    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Preprocessing family, reconstruction loss, and empirical "
        "value scale for each assay. Continuous scales report "
        "the 1st percentile, median, and 99th percentile on a subsample, and mutation "
        "reports the fraction of ones. Feature-level missingness is remasked after "
        "$z$-scoring and zero-filled only at model entry (Methods, "
        "Section~\\ref{sec:cohorts}).}"
    )
    lines.append("\\label{tab:assay-scale}")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append("\\begin{tabular}{p{1.7cm}p{3.6cm}p{2.8cm}p{4.2cm}}")
    lines.append("\\toprule")
    lines.append("Assay & Fold preprocessing & Reconstruction & Value summary \\\\")
    lines.append("\\midrule")
    for a in assays:
        lines.append(
            f"{_latex_escape_plain(a.label)} & "
            f"{a.preprocess} & "
            f"{a.recon} & "
            f"{_latex_escape_plain(a.value_summary)} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")

    # ---- Table B: cohort coverage ----
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Primary-tumour coverage by cohort and assay "
        "(sample\\_type\\_id $= 01$). "
        "Complete-case $n$ is the intersection over the six assays. "
        "Feature widths match Table~\\ref{tab:assay-catalogue}.}"
    )
    lines.append("\\label{tab:cohort-coverage}")
    lines.append("\\footnotesize")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append("\\begin{tabular}{lrrrrrrr}")
    lines.append("\\toprule")
    lines.append(
        "Cohort & RNA & CNV & Meth.\\ & Mut.\\ & miRNA & RPPA & Complete \\\\"
    )
    lines.append("\\midrule")
    for c in coverage:
        disp = COHORT_DISPLAY.get(c.cohort, c.cohort.upper())
        pa = c.per_assay
        lines.append(
            f"{disp} & "
            f"{_fmt_int(pa['rnaseq'].n_samples)} & "
            f"{_fmt_int(pa['scnv'].n_samples)} & "
            f"{_fmt_int(pa['methylation'].n_samples)} & "
            f"{_fmt_int(pa['mutation'].n_samples)} & "
            f"{_fmt_int(pa['mirna'].n_samples)} & "
            f"{_fmt_int(pa['rppa'].n_samples)} & "
            f"{_fmt_int(c.n_complete_case)} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cohorts",
        nargs="+",
        default=list(FUSION_BENCHMARK_COHORTS),
        help="Cohorts to profile (default: the benchmark cohorts).",
    )
    p.add_argument("--data-dir", type=Path, default=Path(PANCAN_DIR))
    p.add_argument("--cache-root", type=Path, default=Path(PANCAN_CACHE_DIR))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--force",
        action="store_true",
        help="Rebuild pancan cohort caches even if present.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    assays, coverage, sidecar = profile_assays(
        args.cohorts,
        data_dir=args.data_dir,
        cache_root=args.cache_root,
        force=args.force,
    )
    tex = render_latex(assays, coverage)
    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex, encoding="utf-8")
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info("Wrote %s", out)
    logger.info("Wrote %s", json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
