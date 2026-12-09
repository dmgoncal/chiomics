"""CPTAC multi-omics discovery and loading (``data/cptac``).

CPTAC filenames are irregular across cancers (``protein`` vs ``proteome``,
``hnscc`` vs ``hnsc``, inconsistent tumor/normal splitting per modality), so
files are discovered by scanning the data directory and parsing filenames
with modality alias tables rather than assumed from a fixed naming scheme.
"""

from __future__ import annotations

import glob
import logging
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd

from chiomics.common.constants import CPTAC_DIR
from chiomics.data.clinical_harmonization import (
    load_clinical_samples_by_variable,
    resolve_cptac_harmonized_target,
)
from chiomics.data.utils import align_datasets, drop_all_nan_omics_samples

logger = logging.getLogger(__name__)


# CPTAC study code -> closest TCGA project code in data/tcga.
CPTAC_TO_TCGA: Dict[str, str] = {
    "brca": "brca",
    "ccrcc": "kirc",
    "coad": "coadread",
    "gbm": "gbm",
    "hnscc": "hnsc",
    "lscc": "lusc",
    "luad": "luad",
    "ov": "ov",
    "pdac": "paad",
    "ucec": "ucec",
}

# Some CPTAC exports use TCGA-style cancer codes for a subset of modalities
# (e.g. "hnsc_mirna_tumor.tsv" alongside "hnscc_protein_tumor.tsv").
CANCER_ALIASES: Dict[str, str] = {"hnsc": "hnscc"}

# Normalize CPTAC modality-naming quirks (proteome/protein, glycoprotein/glyco).
MODALITY_ALIASES: Dict[str, str] = {
    "proteome": "protein",
    "protein": "protein",
    "glyco": "glyco",
    "glycoprotein": "glyco",
    "olinkedglycoprotein": "olinked_glyco",
    "rnaseq": "rnaseq",
    "scnv": "scnv",
    "clinical": "clinical",
    "methylation": "methylation",
    "mirna": "mirna",
    "rppa": "rppa",
    "mutation": "mutation",
    "phosphoproteomics": "phosphoproteomics",
    "phosphoproteome": "phosphoproteomics",
    "acetylproteomics": "acetylproteomics",
    "acetylproteome": "acetylproteomics",
}

FILENAME_RE = re.compile(
    r"^(?P<cancer>[a-z0-9]+)_(?P<rest>.+?)(?:_(?P<tissue>normal|tumor))?\.tsv$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CptacFileRef:
    cancer: str
    modality: str
    tissue: Optional[str]  # None when the file is not tissue-split
    path: str


def _is_xlsx_bytes(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"PK\x03\x04"
    except OSError:
        return False


def discover_cptac_files(data_dir: str = CPTAC_DIR) -> List[CptacFileRef]:
    """Scan ``data_dir`` and parse every CPTAC tsv filename into a ref.

    Skips files that fail to parse or are Excel workbooks mislabeled with a
    ``.tsv`` extension (e.g. ``pdac_olinkedglycoprotein.tsv``).
    """
    refs: List[CptacFileRef] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.tsv"))):
        name = os.path.basename(path).replace(" ", "")
        match = FILENAME_RE.match(name)
        if not match:
            logger.debug("Skipping unparseable CPTAC filename: %s", name)
            continue
        if _is_xlsx_bytes(path):
            logger.warning("Skipping %s: looks like an Excel workbook, not a tsv.", name)
            continue
        cancer = CANCER_ALIASES.get(match.group("cancer").lower(), match.group("cancer").lower())
        modality_raw = match.group("rest").lower().strip()
        modality = MODALITY_ALIASES.get(modality_raw, modality_raw)
        tissue = match.group("tissue")
        refs.append(CptacFileRef(cancer=cancer, modality=modality, tissue=tissue, path=path))
    return refs


def resolve_cptac_path(
    cancer: str,
    modality: str,
    tissue: Optional[str] = None,
    data_dir: str = CPTAC_DIR,
) -> Optional[str]:
    """Find the file for (cancer, modality, tissue), tolerating naming quirks.

    When ``tissue`` is requested but the modality is not tissue-split for
    that cancer (e.g. ``coad_rnaseq.tsv`` covers both), falls back to the
    untissued file.
    """
    cancer = CANCER_ALIASES.get(cancer.lower(), cancer.lower())
    modality = MODALITY_ALIASES.get(modality.lower(), modality.lower())
    refs = [r for r in discover_cptac_files(data_dir) if r.cancer == cancer and r.modality == modality]
    if not refs:
        return None
    if tissue is not None:
        tissue = tissue.lower()
        exact = [r for r in refs if r.tissue == tissue]
        if exact:
            return exact[0].path
        untissued = [r for r in refs if r.tissue is None]
        if untissued:
            return untissued[0].path
        return None
    untissued = [r for r in refs if r.tissue is None]
    if untissued:
        return untissued[0].path
    return refs[0].path


def load_cptac_omic(
    cancer: str,
    modality: str,
    tissue: Optional[str] = None,
    data_dir: str = CPTAC_DIR,
) -> pd.DataFrame:
    """Load one CPTAC omic matrix, samples as rows (mirrors ``data.utils.get_omic``).

    No preprocessing is applied here; fold-wise fitting happens downstream
    via the existing ``OmicPreprocessor`` (chiomics.data.utils), consistent
    with how the TCGA pipeline avoids leakage across train/val/test.
    """
    path = resolve_cptac_path(cancer, modality, tissue, data_dir)
    if path is None:
        raise FileNotFoundError(
            f"No CPTAC file for cancer={cancer!r} modality={modality!r} tissue={tissue!r} "
            f"under {data_dir}"
        )
    df = pd.read_csv(path, sep="\t", index_col=0, header=0)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.T


def load_cptac_clinical(cancer: str, data_dir: str = CPTAC_DIR) -> pd.DataFrame:
    path = resolve_cptac_path(cancer, "clinical", tissue=None, data_dir=data_dir)
    if path is None:
        raise FileNotFoundError(f"No CPTAC clinical file for cancer={cancer!r} under {data_dir}")
    df, _declared = load_clinical_samples_by_variable(path)
    return df


def load_cptac_supervised_target(
    cancer: str,
    target: str,
    data_dir: str = CPTAC_DIR,
) -> pd.Series:
    """Return harmonized supervised target for one CPTAC cancer."""
    if target not in ("status_h", "pathologic_stage_h"):
        raise ValueError(f"Unsupported harmonized target {target!r}")
    clinical_df = load_cptac_clinical(cancer, data_dir=data_dir)
    return resolve_cptac_harmonized_target(clinical_df, cancer, target)


def load_cptac_context(
    cancer: str,
    modalities: Sequence[str],
    tissue: str = "tumor",
    missing_values: bool = True,
    data_dir: str = CPTAC_DIR,
) -> Dict[str, pd.DataFrame]:
    """Load and sample-align a set of non-glyco omics for one cancer/tissue.

    Returns a dict keyed by modality name, each a samples x features
    DataFrame aligned to a common sample index (outer join when
    ``missing_values=True``, keeping samples missing some modalities as
    all-NaN rows for ``modality_presence`` masking downstream; inner join
    otherwise). Modalities missing on disk for this cancer are silently
    skipped with a warning, so callers can request a superset across cohorts.
    """
    loaded: Dict[str, pd.DataFrame] = {}
    for modality in modalities:
        try:
            loaded[modality] = load_cptac_omic(cancer, modality, tissue=tissue, data_dir=data_dir)
        except FileNotFoundError:
            logger.warning(
                "Modality '%s' not available for CPTAC %s (%s); skipping.",
                modality, cancer, tissue,
            )
    if not loaded:
        raise FileNotFoundError(
            f"None of the requested modalities {list(modalities)} are available "
            f"for CPTAC cancer={cancer!r}."
        )
    how = "outer" if missing_values else "inner"
    aligned = align_datasets(loaded, how=how)
    return drop_all_nan_omics_samples(aligned)
