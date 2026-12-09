"""Molecular subtype labels (``molecular_subtype_h``).

LinkedOmics / Xena recipes (``subtype_source="linkedomics"``, default)
--------------------------------------------------------------------
- BRCA: LinkedOmics ``PAM50`` (fallback: Xena ``PAM50Call_RNAseq``).
- GBM: Xena ``GeneExp_Subtype`` (Verhaak).
- LUAD: Xena ``Expression_Subtype``.
- SARC: collapsed ``histological_type``.
- STAD: Pan-Cancer Atlas Hub ``TCGASubtype.20170308`` Pan-GI molecular classes
  (EBV / MSI<-HM-indel / GS / CIN), restricted to STAD barcodes. Fallback:
  Lauren-like classes from ``histological_type``.

PanCancer Atlas recipes (``subtype_source="pancan"``)
----------------------------------------------------
- BRCA / STAD / UCEC: ``data/pancan/subtype.tsv`` ``Subtype_Selected``
  (strip cohort prefix; drop Normal / HM-SNV / ESCC / ``*.NA``).
- LGG: Selected pan-glioma tokens collapsed to Ceccarelli-style three classes
  (IDHmut_codel / IDHmut_noncodel / IDHwt).
- SARC: ``data/pancan/survival.tsv`` ``histological_type`` collapse
  (Selected has no SARC rows).
- LUAD: Selected; GBM: Xena Verhaak.

Downloaded Xena matrices are cached under ``data/tcga/subtypes/``.
"""

from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from chiomics.common.constants import PANCAN_DIR, TCGA_DIR
from chiomics.data.clinical_harmonization import (
    MISSING_TOKENS,
    is_missing,
    load_clinical_samples_by_variable,
    normalize_name,
)

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

SUBTYPE_DIR = Path(TCGA_DIR) / "subtypes"

XENA_URL_TEMPLATE = (
    "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/"
    "TCGA.{cohort}.sampleMap%2F{cohort}_clinicalMatrix"
)

#: Pan-Cancer Atlas Hub curated multi-platform subtype table (includes Pan-GI).
PANCAN_SUBTYPE_URL = (
    "https://pancanatlas.xenahubs.net/download/TCGASubtype.20170308.tsv.gz"
)
PANCAN_SUBTYPE_FILENAME = "TCGASubtype.20170308.tsv.gz"

#: Canonical endpoint name used across loaders / experiments.
MOLECULAR_SUBTYPE_ENDPOINT = "molecular_subtype_h"

_SIX_ASSAYS: Tuple[str, ...] = ("rnaseq", "scnv", "methylation", "mutation", "mirna", "rppa")

#: PanCancer Atlas cohorts of the fusion benchmark (Chapter 7).
FUSION_BENCHMARK_COHORTS: Tuple[str, ...] = ("brca", "ucec", "lgg", "stad", "sarc")

COHORT_MODALITIES: Dict[str, Tuple[str, ...]] = {c: _SIX_ASSAYS for c in FUSION_BENCHMARK_COHORTS}

#: Assays from which each cohort's subtype label is derived.
LABEL_DEFINING_LAYERS: Dict[str, Tuple[str, ...]] = {
    "brca": ("rnaseq",),
    "ucec": ("mutation", "scnv"),
    "lgg": ("mutation", "scnv", "methylation"),
    "stad": ("mutation", "scnv", "methylation"),
    "sarc": (),  # histology; no omic layer defines the label
}


def cohort_modalities(cohort: str) -> List[str]:
    return list(COHORT_MODALITIES[cohort.lower()])

_PAM50_MAP = {
    "luma": "LumA",
    "luminal_a": "LumA",
    "luminal a": "LumA",
    "lumb": "LumB",
    "luminal_b": "LumB",
    "luminal b": "LumB",
    "basal": "Basal",
    "basal_like": "Basal",
    "basal-like": "Basal",
    "her2": "Her2",
    "her2_enriched": "Her2",
    "her2-enriched": "Her2",
    "normal": None,  # drop Normal-like from classification
    "normal_like": None,
    "normal-like": None,
}

_VERHAAK_MAP = {
    "mesenchymal": "Mesenchymal",
    "classical": "Classical",
    "proneural": "Proneural",
    "neural": "Neural",
}

_LUAD_EXPR_MAP = {
    "bronchioid": "Bronchioid",
    "squamoid": "Squamoid",
    "magnoid": "Magnoid",
}

_SARC_COLLAPSE = (
    (re.compile(r"leiomyosarcoma|lms"), "LMS"),
    (re.compile(r"dedifferentiated\s*liposarcoma|ddlps"), "DDLPS"),
    (re.compile(r"myxofibrosarcoma|mfs"), "MFS"),
    (re.compile(r"undifferentiated\s*pleomorphic|ups|pleomorphic\s*mfh"), "UPS"),
    (re.compile(r"malignant\s*peripheral\s*nerve|mpnst"), "MPNST"),
    (re.compile(r"synovial"), "SS"),
)

#: Pan-GI (Liu et al., Cancer Cell 2018) → classic STAD Nature taxonomy.
#: ``HM-indel`` is the Pan-GI hypermutated-indel class (≈ MSI).
_STAD_PAN_GI_MAP = {
    "ebv": "EBV",
    "hm-indel": "MSI",
    "hm_indel": "MSI",
    "msi": "MSI",
    "msi-h": "MSI",
    "msi_h": "MSI",
    "gs": "GS",
    "cin": "CIN",
    # Explicitly dropped: HM-SNV (rare), ESCC (not gastric adenocarcinoma).
}

#: UCEC TCGA genomic subtypes (Kandoth / Levine; PanCan Selected).
_UCEC_MAP = {
    "cn_high": "CN_HIGH",
    "cn-high": "CN_HIGH",
    "cnhigh": "CN_HIGH",
    "cn_low": "CN_LOW",
    "cn-low": "CN_LOW",
    "cnlow": "CN_LOW",
    "msi": "MSI",
    "pole": "POLE",
}

#: Pan-glioma Selected tokens → Ceccarelli-style three-class glioma taxonomy.
#: Codel → IDH-mutant 1p/19q-codeleted; G-CIMP → IDH-mutant non-codel;
#: Classic / Mesenchymal / PA-like / LGm6-GBM → IDH-wildtype.
_LGG_CECCARELLI_MAP = {
    "codel": "IDHmut_codel",
    "g-cimp-high": "IDHmut_noncodel",
    "g_cimp_high": "IDHmut_noncodel",
    "gcimp-high": "IDHmut_noncodel",
    "g-cimp-low": "IDHmut_noncodel",
    "g_cimp_low": "IDHmut_noncodel",
    "gcimp-low": "IDHmut_noncodel",
    "mesenchymal-like": "IDHwt",
    "mesenchymal_like": "IDHwt",
    "classic-like": "IDHwt",
    "classic_like": "IDHwt",
    "pa-like": "IDHwt",
    "pa_like": "IDHwt",
    "lgm6-gbm": "IDHwt",
    "lgm6_gbm": "IDHwt",
}


def _strip_sample(sample_id: str) -> str:
    """Normalize TCGA barcodes to the patient+sample stem used for joins."""
    s = str(sample_id).strip().replace(".", "-")
    # Drop vial / aliquot suffixes beyond the 15-char sample barcode when present.
    parts = s.split("-")
    if len(parts) >= 4 and parts[0].upper() == "TCGA":
        return "-".join(parts[:4]).upper()
    return s.upper()


def _patient_barcode(sample_id: str) -> str:
    s = _strip_sample(sample_id)
    parts = s.split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return s


def xena_clinical_path(cohort: str, subtype_dir: Optional[PathLike] = None) -> Path:
    root = Path(subtype_dir) if subtype_dir is not None else SUBTYPE_DIR
    return root / f"{cohort.lower()}_xena_clinical.tsv"


def pancan_subtype_path(subtype_dir: Optional[PathLike] = None) -> Path:
    root = Path(subtype_dir) if subtype_dir is not None else SUBTYPE_DIR
    return root / PANCAN_SUBTYPE_FILENAME


def ensure_xena_clinical(
    cohort: str,
    *,
    subtype_dir: Optional[PathLike] = None,
    force: bool = False,
) -> Path:
    """Download the UCSC Xena clinical matrix for *cohort* if missing."""
    path = xena_clinical_path(cohort, subtype_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0 and not force:
        return path
    url = XENA_URL_TEMPLATE.format(cohort=cohort.upper())
    try:
        import urllib.request

        logger.info("Downloading Xena clinical matrix for %s from %s", cohort, url)
        urllib.request.urlretrieve(url, path)
    except Exception as exc:  # noqa: BLE001
        if path.is_file() and path.stat().st_size > 0:
            logger.warning("Xena download failed (%s); using cached %s", exc, path)
            return path
        raise RuntimeError(
            f"Failed to download Xena clinical matrix for {cohort}: {exc}"
        ) from exc
    return path


def ensure_pancan_subtypes(
    *,
    subtype_dir: Optional[PathLike] = None,
    force: bool = False,
) -> Path:
    """Download the Pan-Cancer Atlas Hub ``TCGASubtype.20170308`` table if missing."""
    path = pancan_subtype_path(subtype_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0 and not force:
        return path
    try:
        import urllib.request

        logger.info("Downloading PanCanAtlas subtypes from %s", PANCAN_SUBTYPE_URL)
        urllib.request.urlretrieve(PANCAN_SUBTYPE_URL, path)
    except Exception as exc:  # noqa: BLE001
        if path.is_file() and path.stat().st_size > 0:
            logger.warning("PanCan subtype download failed (%s); using cached %s", exc, path)
            return path
        raise RuntimeError(
            f"Failed to download PanCanAtlas subtype table: {exc}"
        ) from exc
    return path


def _clean_token(value) -> Optional[str]:
    if is_missing(value):
        return None
    text = str(value).strip()
    if text in {"-", ".", "--"}:
        return None
    if normalize_name(text) in MISSING_TOKENS or text.lower() in MISSING_TOKENS:
        return None
    # PanCanAtlas Selected uses tokens like ``GBM_LGG.NA`` / ``UCEC.NA``.
    if text.upper() == "NA" or text.upper().endswith(".NA"):
        return None
    return text


def _strip_selected_prefix(value: str) -> str:
    """``BRCA.LumA`` / ``GI.CIN`` / ``LUAD.5`` → class token after first ``.``."""
    text = str(value).strip()
    if "." in text:
        return text.split(".", 1)[1]
    return text


def _map_luad_selected(value) -> Optional[str]:
    """Keep PanCanAtlas LUAD integrative clusters as ``1``…``6`` strings."""
    raw = _clean_token(value)
    if raw is None:
        return None
    token = _strip_selected_prefix(raw)
    token = token.strip()
    if token.isdigit() and token in {str(i) for i in range(1, 7)}:
        return token
    # Already unprefixed digit
    if raw.isdigit() and raw in {str(i) for i in range(1, 7)}:
        return raw
    return None


def _map_selected_pam50(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    return _map_pam50(_strip_selected_prefix(raw))


def _map_selected_stad(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    return _map_stad_pan_gi(_strip_selected_prefix(raw))


def _map_ucec(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    token = _strip_selected_prefix(raw)
    key = normalize_name(token)
    if key in _UCEC_MAP:
        return _UCEC_MAP[key]
    key_compact = key.replace("_", "")
    if key_compact in _UCEC_MAP:
        return _UCEC_MAP[key_compact]
    upper = key.upper()
    if upper in {"CN_HIGH", "CN_LOW", "MSI", "POLE"}:
        return upper
    return None


def _map_selected_ucec(value) -> Optional[str]:
    return _map_ucec(value)


def _map_lgg_ceccarelli(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    token = _strip_selected_prefix(raw)
    key = normalize_name(token)
    if key in _LGG_CECCARELLI_MAP:
        return _LGG_CECCARELLI_MAP[key]
    # Hyphenated aliases (normalize_name already maps "-" → "_").
    key_hyphen = key.replace("_", "-")
    if key_hyphen in _LGG_CECCARELLI_MAP:
        return _LGG_CECCARELLI_MAP[key_hyphen]
    for canon in ("IDHmut_codel", "IDHmut_noncodel", "IDHwt"):
        if key == normalize_name(canon):
            return canon
    return None


def _map_selected_lgg(value) -> Optional[str]:
    return _map_lgg_ceccarelli(value)


def _map_pam50(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    key = normalize_name(raw).replace("_", " ")
    key_compact = normalize_name(raw)
    if key_compact in _PAM50_MAP:
        return _PAM50_MAP[key_compact]
    if key in _PAM50_MAP:
        return _PAM50_MAP[key]
    # Already canonical?
    for canon in ("LumA", "LumB", "Basal", "Her2"):
        if raw.lower() == canon.lower():
            return canon
    return None


def _map_verhaak(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    return _VERHAAK_MAP.get(normalize_name(raw), None)


def _map_luad_expr(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    return _LUAD_EXPR_MAP.get(normalize_name(raw), None)


def _map_sarc_histology(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    text = normalize_name(raw).replace("_", " ")
    for pattern, label in _SARC_COLLAPSE:
        if pattern.search(text):
            return label
    return None


def _map_stad_lauren(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    text = normalize_name(raw)
    if "diffuse" in text or "signet" in text:
        return "Diffuse"
    if "intestinal" in text:
        return "Intestinal"
    if "adenocarcinoma" in text and "nos" in text:
        return None  # NOS is not a Lauren class
    return None


def _map_stad_pan_gi(value) -> Optional[str]:
    raw = _clean_token(value)
    if raw is None:
        return None
    # Accept ``CIN``, ``HM-indel``, or ``GI.CIN`` / ``GI.HM-indel``.
    token = str(raw).split(".")[-1]
    return _STAD_PAN_GI_MAP.get(normalize_name(token))


def _stad_barcode_universe(subtype_dir: Optional[PathLike] = None) -> pd.Index:
    """Sample barcodes belonging to the STAD cohort (for filtering Pan-GI rows)."""
    barcodes: List[str] = []
    try:
        path = Path(TCGA_DIR) / "stad_clinical.tsv"
        if path.is_file():
            df, _ = load_clinical_samples_by_variable(path)
            barcodes.extend(_strip_sample(i) for i in df.index)
    except Exception as exc:  # noqa: BLE001
        logger.debug("LinkedOmics STAD barcode load failed: %s", exc)
    try:
        xena = _load_xena("stad", subtype_dir=subtype_dir)
        barcodes.extend(str(i) for i in xena.index)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Xena STAD barcode load failed: %s", exc)
    if not barcodes:
        raise RuntimeError("No STAD barcodes available to restrict Pan-GI subtypes")
    return pd.Index(sorted(set(barcodes)))


def _series_from_pancan_stad(
    *,
    subtype_dir: Optional[PathLike] = None,
) -> pd.Series:
    """STAD molecular subtypes from PanCanAtlas Pan-GI labels (EBV/MSI/GS/CIN)."""
    path = ensure_pancan_subtypes(subtype_dir=subtype_dir)
    open_fn = gzip.open if str(path).endswith(".gz") else open
    with open_fn(path, "rt") as handle:
        df = pd.read_csv(handle, sep="\t", low_memory=False)
    if "sampleID" not in df.columns:
        raise KeyError("PanCan subtype table missing sampleID")
    # Prefer the raw Pan-GI token in Subtype_other; fall back to Subtype_Selected.
    label_col = "Subtype_other" if "Subtype_other" in df.columns else "Subtype_Selected"
    if label_col not in df.columns:
        raise KeyError("PanCan subtype table missing Subtype_other/Subtype_Selected")
    df = df.copy()
    df.index = df["sampleID"].map(_strip_sample)
    mapped = df[label_col].map(_map_stad_pan_gi)
    # Restrict to STAD barcodes so ESCA/COAD/READ Pan-GI rows are excluded.
    stad_ids = _stad_barcode_universe(subtype_dir=subtype_dir)
    stad_patients = {_patient_barcode(s) for s in stad_ids}
    keep_idx = [
        i
        for i in mapped.index
        if i in stad_ids or _patient_barcode(i) in stad_patients
    ]
    out = mapped.loc[keep_idx]
    out = out[~out.index.duplicated(keep="first")]
    out.name = MOLECULAR_SUBTYPE_ENDPOINT
    if out.notna().sum() == 0:
        raise RuntimeError("No STAD Pan-GI molecular subtype labels after filtering")
    return out


def _load_xena(cohort: str, subtype_dir: Optional[PathLike] = None) -> pd.DataFrame:
    path = ensure_xena_clinical(cohort, subtype_dir=subtype_dir)
    df = pd.read_csv(path, sep="\t", low_memory=False)
    if "sampleID" in df.columns:
        df = df.set_index("sampleID", drop=False)
    elif "bcr_sample_barcode" in df.columns:
        df = df.set_index("bcr_sample_barcode", drop=False)
    df.index = df.index.map(_strip_sample)
    return df


def _series_from_xena(
    cohort: str,
    column: str,
    mapper,
    *,
    subtype_dir: Optional[PathLike] = None,
) -> pd.Series:
    df = _load_xena(cohort, subtype_dir=subtype_dir)
    if column not in df.columns:
        raise KeyError(f"{cohort} Xena clinical missing column {column!r}")
    mapped = df[column].map(mapper)
    return pd.Series(mapped.values, index=df.index, name=MOLECULAR_SUBTYPE_ENDPOINT)


def _series_from_linkedomics(cohort: str, column: str, mapper) -> pd.Series:
    path = Path(TCGA_DIR) / f"{cohort}_clinical.tsv"
    df, _ = load_clinical_samples_by_variable(path)
    if column not in df.columns:
        raise KeyError(f"{cohort} LinkedOmics clinical missing {column!r}")
    mapped = df[column].map(mapper)
    idx = pd.Index([_strip_sample(i) for i in df.index])
    return pd.Series(mapped.values, index=idx, name=MOLECULAR_SUBTYPE_ENDPOINT)


def _load_local_pancan_subtype_table(
    pancan_dir: Optional[PathLike] = None,
) -> pd.DataFrame:
    from chiomics.data.pancan import load_subtype_table

    return load_subtype_table(pancan_dir if pancan_dir is not None else PANCAN_DIR)


def _series_from_local_pancan_selected(
    cohort: str,
    mapper,
    *,
    pancan_dir: Optional[PathLike] = None,
    label_col: str = "Subtype_Selected",
) -> pd.Series:
    """Map ``Subtype_Selected`` (or alternate col) for one TCGA project code."""
    from chiomics.data.pancan import load_survival_table, normalize_barcode

    sub = _load_local_pancan_subtype_table(pancan_dir)
    surv = load_survival_table(pancan_dir if pancan_dir is not None else PANCAN_DIR)
    code = cohort.upper()
    # Restrict to this cancer via survival abbrev join.
    sub = sub.merge(
        surv[["sample", "cancer type abbreviation"]],
        on="sample",
        how="inner",
    )
    sub = sub[sub["cancer type abbreviation"].str.upper() == code]
    if label_col not in sub.columns:
        raise KeyError(f"PANCAN subtype table missing {label_col!r}")
    mapped = sub[label_col].map(mapper)
    idx = pd.Index([normalize_barcode(s) for s in sub["sample"]])
    out = pd.Series(mapped.values, index=idx, name=MOLECULAR_SUBTYPE_ENDPOINT)
    out = out[~out.index.duplicated(keep="first")]
    return out


def _series_from_pancan_sarc_histology(
    *,
    pancan_dir: Optional[PathLike] = None,
) -> pd.Series:
    from chiomics.data.pancan import load_pancan_clinical_view

    clin = load_pancan_clinical_view("sarc", data_dir=pancan_dir or PANCAN_DIR)
    if "histological_type" not in clin.columns:
        raise KeyError("PANCAN survival view missing histological_type for SARC")
    mapped = clin["histological_type"].map(_map_sarc_histology)
    return pd.Series(
        mapped.values, index=clin.index, name=MOLECULAR_SUBTYPE_ENDPOINT
    )


def load_raw_subtype_labels(
    cohort: str,
    *,
    subtype_dir: Optional[PathLike] = None,
    subtype_source: str = "linkedomics",
    pancan_dir: Optional[PathLike] = None,
) -> pd.Series:
    """Return raw string subtype labels indexed by TCGA sample barcode.

    Parameters
    ----------
    subtype_source
        ``"linkedomics"`` (LinkedOmics / Xena recipes) or ``"pancan"``
        (``data/pancan`` Selected / histology recipes).
    """
    c = cohort.lower()
    source = str(subtype_source).lower().strip()
    if source not in {"linkedomics", "pancan"}:
        raise ValueError(
            f"subtype_source must be 'linkedomics' or 'pancan', got {subtype_source!r}"
        )

    if source == "pancan":
        if c == "brca":
            return _series_from_local_pancan_selected(
                c, _map_selected_pam50, pancan_dir=pancan_dir
            )
        if c == "stad":
            # Prefer Subtype_other (raw Pan-GI); fall back to Selected.
            try:
                return _series_from_local_pancan_selected(
                    c,
                    _map_selected_stad,
                    pancan_dir=pancan_dir,
                    label_col="Subtype_other",
                )
            except Exception:  # noqa: BLE001
                return _series_from_local_pancan_selected(
                    c, _map_selected_stad, pancan_dir=pancan_dir
                )
        if c == "ucec":
            return _series_from_local_pancan_selected(
                c, _map_selected_ucec, pancan_dir=pancan_dir
            )
        if c == "lgg":
            return _series_from_local_pancan_selected(
                c, _map_selected_lgg, pancan_dir=pancan_dir
            )
        if c == "luad":
            return _series_from_local_pancan_selected(
                c, _map_luad_selected, pancan_dir=pancan_dir
            )
        if c == "gbm":
            # Verhaak classes from Xena, not the Selected pan-glioma tokens.
            return _series_from_xena(
                c, "GeneExp_Subtype", _map_verhaak, subtype_dir=subtype_dir
            )
        if c == "sarc":
            return _series_from_pancan_sarc_histology(pancan_dir=pancan_dir)
        raise ValueError(f"No PANCAN subtype recipe for cohort {cohort!r}")

    # LinkedOmics / Xena recipes
    if c == "brca":
        try:
            return _series_from_linkedomics(c, "PAM50", _map_pam50)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LinkedOmics PAM50 failed (%s); using Xena", exc)
            return _series_from_xena(
                c, "PAM50Call_RNAseq", _map_pam50, subtype_dir=subtype_dir
            )
    if c == "gbm":
        return _series_from_xena(
            c, "GeneExp_Subtype", _map_verhaak, subtype_dir=subtype_dir
        )
    if c == "luad":
        return _series_from_xena(
            c, "Expression_Subtype", _map_luad_expr, subtype_dir=subtype_dir
        )
    if c == "sarc":
        try:
            return _series_from_linkedomics(c, "histological_type", _map_sarc_histology)
        except Exception:
            return _series_from_xena(
                c, "histological_type", _map_sarc_histology, subtype_dir=subtype_dir
            )
    if c == "stad":
        try:
            return _series_from_pancan_stad(subtype_dir=subtype_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "PanCanAtlas STAD molecular subtypes failed (%s); "
                "falling back to Lauren histology",
                exc,
            )
            try:
                return _series_from_linkedomics(
                    c, "histological_type", _map_stad_lauren
                )
            except Exception:
                return _series_from_xena(
                    c, "histological_type", _map_stad_lauren, subtype_dir=subtype_dir
                )
    raise ValueError(f"No subtype recipe for cohort {cohort!r}")


def encode_subtype_labels(labels: pd.Series) -> Tuple[pd.Series, List[str]]:
    """Map string labels to contiguous integer codes (NA preserved).

    Returns ``(codes, class_names)`` where ``class_names[i]`` is the label for
    code ``i``. Rare classes are kept; callers may drop them for CV.
    """
    clean = labels.copy()
    present = sorted({str(v) for v in clean.dropna().unique()})
    mapping = {name: i for i, name in enumerate(present)}
    codes = clean.map(lambda v: mapping.get(str(v), pd.NA) if not is_missing(v) else pd.NA)
    out = pd.Series(codes, index=labels.index, dtype="Int64", name=MOLECULAR_SUBTYPE_ENDPOINT)
    return out, present


def resolve_molecular_subtype(
    cohort: str,
    sample_index: Optional[Sequence[str]] = None,
    *,
    subtype_dir: Optional[PathLike] = None,
    subtype_source: str = "linkedomics",
    pancan_dir: Optional[PathLike] = None,
    min_class_count: int = 10,
) -> Tuple[pd.Series, List[str], Dict[str, int]]:
    """Harmonized integer subtype target for *cohort*.

    Parameters
    ----------
    sample_index
        Optional sample IDs (may be ``project::idx::barcode`` prefixed). Labels
        are aligned by TCGA barcode / patient barcode.
    subtype_source
        ``"linkedomics"`` (default) or ``"pancan"``.
    min_class_count
        Classes with fewer labeled samples are set to NA (and dropped from the
        class list) to keep stratified CV feasible.

    Returns
    -------
    codes, class_names, class_counts
    """
    raw = load_raw_subtype_labels(
        cohort,
        subtype_dir=subtype_dir,
        subtype_source=subtype_source,
        pancan_dir=pancan_dir,
    )
    # Drop rare classes on the raw label table first.
    counts = raw.value_counts(dropna=True)
    keep = {lab for lab, n in counts.items() if int(n) >= int(min_class_count)}
    raw = raw.where(raw.map(lambda v: v in keep if not is_missing(v) else False), other=pd.NA)
    codes, class_names = encode_subtype_labels(raw)
    class_counts = {name: int(counts.get(name, 0)) for name in class_names}

    if sample_index is None:
        return codes, class_names, class_counts

    # Align to the requested index (supports prefixed IDs).
    # Build a patient → first code map once (Xena sample barcodes → LinkedOmics patients).
    patient_to_code: Dict[str, Any] = {}
    for idx, val in codes.items():
        if is_missing(val):
            continue
        patient_to_code.setdefault(_patient_barcode(idx), val)

    aligned = []
    for sid in sample_index:
        bare = str(sid)
        if "::" in bare:
            bare = bare.split("::")[-1]
        key = _strip_sample(bare)
        patient = _patient_barcode(bare)
        val = codes.get(key, pd.NA)
        if is_missing(val):
            val = patient_to_code.get(patient, pd.NA)
        aligned.append(val)
    out = pd.Series(aligned, index=list(sample_index), dtype="Int64", name=MOLECULAR_SUBTYPE_ENDPOINT)
    return out, class_names, class_counts
