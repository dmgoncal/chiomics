"""PanCancer Atlas loaders (``data/pancan``); ``load_pancan_aligned`` is the entry point.

The LinkedOmics loaders (``data.utils.get_omic``) read ``data/tcga`` instead.
Large multi-cancer matrices (especially methylation ~41GB) are never fully
loaded. Callers must supply a cohort whitelist; the loader streams only the
requested sample columns and writes a per-cohort cache under
``outputs/pancan_cache/``.
"""

from __future__ import annotations

import gzip
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

import numpy as np
import pandas as pd

from chiomics.common.constants import (
    PANCAN_CACHE_DIR,
    PANCAN_DIR,
    ensure_parent_dir,
    ensure_writable_dir,
)
from chiomics.data.clinical_harmonization import (
    discrete_time_horizon_days,
    resolve_tcga_harmonized_target,
)
from chiomics.data.utils import (
    align_datasets,
    drop_all_nan_omics_samples,
    prefix_sample_index,
)

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

#: Refuse whole-matrix loads above this size unless a sample whitelist is set.
LARGE_FILE_BYTES = 2 * 1024 ** 3  # 2 GiB

#: Stream when the on-disk file exceeds this (methylation always streams).
STREAM_FILE_BYTES = 1 * 1024 ** 3  # 1 GiB

OMIC_FILES: Dict[str, str] = {
    "rnaseq": "rnaseq.tsv",
    "mirna": "mirna.tsv",
    "methylation": "methylation.tsv",
    "cnv": "cnv.tsv",
    "scnv": "cnv.tsv",
    "mutation": "mutation.tsv",
    "rppa": "rppa.tsv",
}

CLINICAL_FILES = {
    "phenotype": "phenotype.tsv",
    "survival": "survival.tsv",
    "subtype": "subtype.tsv",
}


def _pancan_path(name: str, data_dir: PathLike = PANCAN_DIR) -> Path:
    return Path(data_dir) / name


def _is_gzip(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def open_pancan_text(path: PathLike):
    """Open a pancan matrix as text, transparently handling gzip RNA."""
    path = Path(path)
    if _is_gzip(path):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def read_matrix_header(path: PathLike) -> List[str]:
    """Return the tab-split header tokens (feature-name col + sample IDs)."""
    with open_pancan_text(path) as handle:
        line = handle.readline()
    if not line:
        return []
    return line.rstrip("\n\r").split("\t")


def normalize_barcode(sample_id: str) -> str:
    """Normalize to dashed TCGA sample stem (up to sample-type digits)."""
    s = str(sample_id).strip().replace(".", "-")
    parts = s.split("-")
    if len(parts) >= 4 and parts[0].upper() == "TCGA":
        sample_type = parts[3]
        # Drop vial letter(s), e.g. ``01A`` → ``01``.
        digits = "".join(ch for ch in sample_type if ch.isdigit())
        if digits:
            parts = list(parts[:4])
            parts[3] = digits[:2] if len(digits) >= 2 else digits
        return "-".join(parts[:4]).upper()
    return s.upper()


def cache_dir_for(cohort: str, cache_root: PathLike = PANCAN_CACHE_DIR) -> Path:
    return Path(cache_root) / str(cohort).lower()


def cache_paths(cohort: str, omic: str, cache_root: PathLike = PANCAN_CACHE_DIR) -> Dict[str, Path]:
    root = cache_dir_for(cohort, cache_root)
    key = "cnv" if omic in ("cnv", "scnv") else str(omic).lower()
    return {
        "X": root / f"{key}_X.npy",
        "samples": root / f"{key}_samples.txt",
        "features": root / f"{key}_features.txt",
        "meta": root / f"{key}_meta.json",
    }


def _write_cache(
    cohort: str,
    omic: str,
    df: pd.DataFrame,
    cache_root: PathLike = PANCAN_CACHE_DIR,
) -> None:
    """Persist samples×features float32 matrix + ID sidecars."""
    paths = cache_paths(cohort, omic, cache_root)
    if not ensure_writable_dir(str(paths["X"].parent)):
        logger.warning("PANCAN cache dir not writable: %s", paths["X"].parent)
        return
    ensure_parent_dir(str(paths["X"]))
    arr = df.to_numpy(dtype=np.float32, copy=False)
    np.save(paths["X"], arr)
    paths["samples"].write_text("\n".join(map(str, df.index)) + "\n", encoding="utf-8")
    paths["features"].write_text("\n".join(map(str, df.columns)) + "\n", encoding="utf-8")
    import json

    paths["meta"].write_text(
        json.dumps(
            {
                "cohort": cohort.lower(),
                "omic": omic,
                "n_samples": int(df.shape[0]),
                "n_features": int(df.shape[1]),
                "created_unix": time.time(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Wrote PANCAN cache %s/%s: %d samples × %d features",
        cohort,
        omic,
        df.shape[0],
        df.shape[1],
    )


def _read_cache(
    cohort: str,
    omic: str,
    cache_root: PathLike = PANCAN_CACHE_DIR,
) -> Optional[pd.DataFrame]:
    paths = cache_paths(cohort, omic, cache_root)
    if not paths["X"].is_file() or not paths["samples"].is_file() or not paths["features"].is_file():
        return None
    arr = np.load(paths["X"])
    samples = [
        line.strip()
        for line in paths["samples"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    features = [
        line.strip()
        for line in paths["features"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if arr.shape != (len(samples), len(features)):
        logger.warning(
            "PANCAN cache shape mismatch for %s/%s (%s vs %d×%d); ignoring cache",
            cohort,
            omic,
            arr.shape,
            len(samples),
            len(features),
        )
        return None
    return pd.DataFrame(arr, index=samples, columns=features)


def load_phenotype(data_dir: PathLike = PANCAN_DIR) -> pd.DataFrame:
    path = _pancan_path(CLINICAL_FILES["phenotype"], data_dir)
    df = pd.read_csv(path, sep="\t", dtype=str)
    df["sample"] = df["sample"].map(normalize_barcode)
    return df


def load_survival_table(data_dir: PathLike = PANCAN_DIR) -> pd.DataFrame:
    path = _pancan_path(CLINICAL_FILES["survival"], data_dir)
    df = pd.read_csv(path, sep="\t", dtype=str)
    df["sample"] = df["sample"].map(normalize_barcode)
    return df


def load_subtype_table(data_dir: PathLike = PANCAN_DIR) -> pd.DataFrame:
    path = _pancan_path(CLINICAL_FILES["subtype"], data_dir)
    df = pd.read_csv(path, sep="\t", dtype=str)
    if "sampleID" in df.columns:
        df = df.rename(columns={"sampleID": "sample"})
    df["sample"] = df["sample"].map(normalize_barcode)
    return df


def cohort_sample_ids(
    cohort: str,
    *,
    tumor_only: bool = True,
    drop_redacted: bool = True,
    data_dir: PathLike = PANCAN_DIR,
) -> pd.Index:
    """Primary-tumor (optional) sample barcodes for a TCGA project code."""
    code = str(cohort).upper()
    surv = load_survival_table(data_dir)
    ph = load_phenotype(data_dir)
    merged = surv.merge(
        ph[["sample", "sample_type_id", "sample_type"]],
        on="sample",
        how="left",
    )
    mask = merged["cancer type abbreviation"].str.upper() == code
    if drop_redacted and "Redaction" in merged.columns:
        red = merged["Redaction"].fillna("").str.strip().str.lower()
        mask &= red != "redacted"
    if tumor_only:
        mask &= merged["sample_type_id"].fillna("").astype(str) == "01"
    ids = merged.loc[mask, "sample"].map(normalize_barcode)
    return pd.Index(sorted(ids.unique()), name="sample")


def omic_file_path(omic: str, data_dir: PathLike = PANCAN_DIR) -> Path:
    key = str(omic).lower()
    if key not in OMIC_FILES:
        raise ValueError(f"Unknown PANCAN omic {omic!r}; known={sorted(OMIC_FILES)}")
    path = _pancan_path(OMIC_FILES[key], data_dir)
    if not path.is_file():
        raise FileNotFoundError(f"PANCAN omic file missing: {path}")
    return path


def _match_header_samples(
    header: Sequence[str],
    wanted: Iterable[str],
) -> List[str]:
    """Map whitelist barcodes to exact header tokens (order preserved)."""
    wanted_norm = {normalize_barcode(s): s for s in wanted}
    # Prefer exact header string keyed by normalized form.
    header_by_norm: Dict[str, str] = {}
    for tok in header[1:]:
        header_by_norm.setdefault(normalize_barcode(tok), tok)
    out: List[str] = []
    seen: Set[str] = set()
    for norm in wanted_norm:
        hit = header_by_norm.get(norm)
        if hit is not None and hit not in seen:
            out.append(hit)
            seen.add(hit)
    return out


def _load_matrix_usecols(
    path: Path,
    keep_header_cols: Sequence[str],
) -> pd.DataFrame:
    """Load features×selected-samples via pandas usecols, return samples×features."""
    header = read_matrix_header(path)
    if not header:
        raise ValueError(f"Empty header in {path}")
    feature_col = header[0]
    # usecols must be homogeneous (all str or all int) — use names.
    usecols = [feature_col] + list(keep_header_cols)
    compression = "gzip" if _is_gzip(path) else None
    df = pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        usecols=usecols,
        compression=compression,
        low_memory=False,
    )
    df = df.apply(pd.to_numeric, errors="coerce")
    # Normalize column barcodes.
    df.columns = [normalize_barcode(c) for c in df.columns]
    return df.T


def _load_matrix_stream(
    path: Path,
    keep_header_cols: Sequence[str],
    *,
    progress_every: int = 50_000,
) -> pd.DataFrame:
    """Stream features×samples, keeping only selected columns (low peak RAM)."""
    header = read_matrix_header(path)
    name_to_idx = {name: i for i, name in enumerate(header)}
    col_idxs = [name_to_idx[c] for c in keep_header_cols if c in name_to_idx]
    if not col_idxs:
        raise ValueError(f"No overlapping sample columns in {path}")

    features: List[str] = []
    # Collect columns as lists then stack (avoids huge intermediate object matrix).
    col_data: List[List[float]] = [[] for _ in col_idxs]
    n_feat = 0
    t0 = time.time()
    with open_pancan_text(path) as handle:
        handle.readline()  # header
        for line in handle:
            parts = line.rstrip("\n\r").split("\t")
            if not parts or parts[0] == "":
                continue
            features.append(parts[0])
            for j, idx in enumerate(col_idxs):
                raw = parts[idx] if idx < len(parts) else ""
                if raw == "" or raw.upper() == "NA":
                    col_data[j].append(np.nan)
                else:
                    try:
                        col_data[j].append(float(raw))
                    except ValueError:
                        col_data[j].append(np.nan)
            n_feat += 1
            if progress_every and n_feat % progress_every == 0:
                logger.info(
                    "Streaming %s: %d features (%.1fs)",
                    path.name,
                    n_feat,
                    time.time() - t0,
                )

    samples = [normalize_barcode(header[i]) for i in col_idxs]
    arr = np.column_stack([np.asarray(col, dtype=np.float32) for col in col_data])
    # arr is features × samples; transpose to samples × features
    df = pd.DataFrame(arr.T, index=samples, columns=features)
    logger.info(
        "Streamed %s: %d samples × %d features in %.1fs",
        path.name,
        df.shape[0],
        df.shape[1],
        time.time() - t0,
    )
    return df


def load_pancan_omic(
    cohort: str,
    omic: str,
    *,
    sample_ids: Optional[Sequence[str]] = None,
    data_dir: PathLike = PANCAN_DIR,
    cache_root: PathLike = PANCAN_CACHE_DIR,
    force: bool = False,
    prefer_stream: Optional[bool] = None,
) -> pd.DataFrame:
    """Load one omic for *cohort* as samples × features (no fold preprocessing).

    Requires an explicit or derived sample whitelist. Refuses to load an entire
    multi-cancer matrix when the file exceeds ``LARGE_FILE_BYTES``.
    """
    omic_key = "scnv" if str(omic).lower() == "scnv" else str(omic).lower()
    cache_omic = "cnv" if omic_key in ("cnv", "scnv") else omic_key

    if not force:
        cached = _read_cache(cohort, cache_omic, cache_root)
        if cached is not None:
            logger.info("Loading PANCAN cache %s/%s %s", cohort, cache_omic, cached.shape)
            # Expose under requested name orientation; values identical for cnv/scnv.
            return cached

    path = omic_file_path(omic_key if omic_key != "scnv" else "cnv", data_dir)
    size = path.stat().st_size
    if sample_ids is None:
        sample_ids = list(cohort_sample_ids(cohort, data_dir=data_dir))
    if not sample_ids:
        raise ValueError(f"Empty sample whitelist for cohort={cohort!r}")

    if size >= LARGE_FILE_BYTES and not sample_ids:
        raise RuntimeError(
            f"Refusing to load entire {path} ({size / 1e9:.1f} GB) without a "
            "cohort sample whitelist"
        )

    header = read_matrix_header(path)
    keep = _match_header_samples(header, sample_ids)
    if not keep:
        raise ValueError(
            f"No samples from cohort={cohort!r} found in {path.name} "
            f"(whitelist n={len(sample_ids)})"
        )

    use_stream = prefer_stream
    if use_stream is None:
        use_stream = size >= STREAM_FILE_BYTES or path.name.startswith("methylation")

    logger.info(
        "Loading PANCAN %s/%s from %s (%d/%d samples, stream=%s, size=%.2f GB)",
        cohort,
        omic_key,
        path.name,
        len(keep),
        len(sample_ids),
        use_stream,
        size / 1e9,
    )
    if use_stream:
        df = _load_matrix_stream(path, keep)
    else:
        df = _load_matrix_usecols(path, keep)

    _write_cache(cohort, cache_omic, df, cache_root)
    # Return the cached float32 copy so a first run sees what later runs see.
    cached = _read_cache(cohort, cache_omic, cache_root)
    return cached if cached is not None else df.astype(np.float32)


def load_pancan_clinical_view(
    cohort: str,
    *,
    data_dir: PathLike = PANCAN_DIR,
) -> pd.DataFrame:
    """Samples x clinical attributes, with survival columns renamed.

    Maps CDR ``OS`` → ``status``, ``OS.time`` → ``overall_survival`` so existing
    ``resolve_tcga_harmonized_target`` / Cox helpers work unchanged.
    """
    code = str(cohort).upper()
    surv = load_survival_table(data_dir)
    ph = load_phenotype(data_dir)
    merged = surv.merge(
        ph[["sample", "sample_type_id", "sample_type", "_primary_disease"]],
        on="sample",
        how="left",
    )
    mask = merged["cancer type abbreviation"].str.upper() == code
    if "Redaction" in merged.columns:
        red = merged["Redaction"].fillna("").str.strip().str.lower()
        mask &= red != "redacted"
    # Prefer primary tumors; keep rows even if phenotype join missed.
    tumor = merged["sample_type_id"].fillna("").astype(str) == "01"
    # If phenotype missing, still keep survival-coded samples for this cancer.
    keep = mask & (tumor | merged["sample_type_id"].isna())
    df = merged.loc[keep].copy()
    df = df.drop_duplicates(subset=["sample"], keep="first")
    df = df.set_index("sample")
    df.index = df.index.map(normalize_barcode)

    # Column names shared with the LinkedOmics clinical tables.
    df["status"] = pd.to_numeric(df.get("OS"), errors="coerce")
    df["overall_survival"] = pd.to_numeric(df.get("OS.time"), errors="coerce")
    if "ajcc_pathologic_tumor_stage" in df.columns:
        df["pathologic_stage"] = df["ajcc_pathologic_tumor_stage"]
    return df


def load_pancan_aligned(
    cohort: str,
    omics_layers: Sequence[str],
    target_list: Sequence[str],
    *,
    missing_values: bool = False,
    data_dir: PathLike = PANCAN_DIR,
    cache_root: PathLike = PANCAN_CACHE_DIR,
    force: bool = False,
    project_idx: int = 0,
    subtype_source: str = "pancan",
) -> Dict[str, Any]:
    """One cohort: per-omic frames and targets, aligned on samples."""
    from chiomics.data.subtypes import (
        MOLECULAR_SUBTYPE_ENDPOINT,
        resolve_molecular_subtype,
    )

    sample_ids = list(cohort_sample_ids(cohort, data_dir=data_dir))
    omics_dict: Dict[str, pd.DataFrame] = {}
    for omic in omics_layers:
        df = load_pancan_omic(
            cohort,
            omic,
            sample_ids=sample_ids,
            data_dir=data_dir,
            cache_root=cache_root,
            force=force,
        )
        # Keep caller-facing key (scnv stays scnv even if file is cnv).
        key = str(omic).lower()
        df = df.copy()
        df.index = prefix_sample_index(cohort, project_idx, df.index)
        omics_dict[key] = df

    clinical = load_pancan_clinical_view(cohort, data_dir=data_dir)
    clinical.index = prefix_sample_index(cohort, project_idx, clinical.index)

    target_dict: Dict[str, pd.Series] = {}
    for t in target_list:
        if t == "tumor_type":
            target_dict[t] = pd.Series(
                [cohort] * len(clinical), index=clinical.index, name=t
            )
        elif t in ("status_h", "pathologic_stage_h") or discrete_time_horizon_days(t):
            target_dict[t] = resolve_tcga_harmonized_target(clinical, t).rename(t)
        elif t == MOLECULAR_SUBTYPE_ENDPOINT or t == "molecular_subtype_h":
            codes, _names, _counts = resolve_molecular_subtype(
                cohort,
                sample_index=list(clinical.index),
                subtype_source=subtype_source,
            )
            target_dict[t] = codes.rename(t)
        else:
            if t not in clinical.columns:
                raise KeyError(f"PANCAN clinical view missing column {t!r}")
            target_dict[t] = clinical[t]

    how = "outer" if missing_values else "inner"
    full = {**omics_dict, "targets": target_dict}
    aligned = align_datasets(full, how=how)
    return drop_all_nan_omics_samples(aligned)
