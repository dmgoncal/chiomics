"""
Clinical variable parsing and cross-cohort harmonization for TCGA / CPTAC.

Provides a unified clinical TSV parser (TCGA attributes-as-rows and CPTAC
samples-as-rows with type-annotation rows) plus harmonizers for vital status
and pathologic stage used as supervised targets (``status_h``,
``pathologic_stage_h``).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]

logger = logging.getLogger(__name__)

MISSING_TOKENS = {
    "",
    "na",
    "nan",
    "none",
    "null",
    "<na>",  # str(pd.NA)
    "unknown",
    "not reported",
    "not available",
    "n/a",
    "[not available]",
    "[unknown]",
    "[not evaluated]",
    "[not applicable]",
}

TYPE_ROW_TOKENS = {
    "idx",
    "cat",
    "bin",
    "con",
    "ord",
    "num",
    "data_type",
    "type",
}

# Per-cohort CPTAC column names for harmonized targets (6 TCGA-search counterparts).
CPTAC_STATUS_COLUMN: Dict[str, Optional[str]] = {
    "brca": None,
    "ccrcc": None,
    "coad": "Vital.Status",
    "hnscc": "overall_free_status",
    "luad": None,
    "ov": None,
}

CPTAC_STAGE_COLUMN: Dict[str, Optional[str]] = {
    "brca": "Stage",
    "ccrcc": "Tumor_Stage_Pathological",
    "coad": "Stage",
    "hnscc": "tumor_stage",
    "luad": "Stage",
    "ov": "Tumor Stage (Pathological) Ovary FIGO Staging System",
    "pdac": "tumor_stage_pathological",
}

# TCGA clinical column for each harmonized target.
TCGA_TARGET_COLUMN = {
    "status_h": "status",
    "pathologic_stage_h": "pathologic_stage",
}

# CPTAC cohorts with methylation files on disk (for transfer stratification).
CPTAC_HAS_METHYLATION = frozenset({"hnscc", "luad"})

_COMPACT_TCGA_STAGE_RE = re.compile(r"stage\s*([ivx1-4]+)", re.IGNORECASE)

_ROMAN_TO_INT = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def is_missing(value) -> bool:
    """True for None / NA / NaN and common clinical missing tokens.

    ``pd.NA`` is checked before ``str(value)``, which would give ``"<NA>"``.
    """
    if value is None:
        return True
    try:
        # Scalar NA/NaT/NaN. Arrays raise ValueError on truthiness — ignore those.
        if pd.isna(value):
            return True
    except (ValueError, TypeError):
        pass
    if isinstance(value, float) and np.isnan(value):
        return True
    text = str(value).strip().lower()
    return text in MISSING_TOKENS


def _read_table(path: PathLike) -> pd.DataFrame:
    path = Path(path)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, sep="\t", dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, sep="\t", dtype=str, encoding="latin-1", errors="replace")


def _has_type_row(row: pd.Series) -> bool:
    tokens = {str(x).strip().lower() for x in row.values if not is_missing(x)}
    return len(tokens & TYPE_ROW_TOKENS) >= 2


def load_clinical_samples_by_variable(
    path: PathLike,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Return samples x variables DataFrame plus optional declared type map."""
    raw = _read_table(path)
    if raw.empty:
        return pd.DataFrame(), {}

    first_col = str(raw.columns[0])
    first_norm = normalize_name(first_col)

    # TCGA-style / CPTAC COAD: attributes as rows, samples as columns.
    if first_norm in {"attrib_name", "attribute", "variable"}:
        df = raw.set_index(raw.columns[0]).T
        df.index.name = "sample_id"
        df.columns = [str(c) for c in df.columns]
        return df, {}

    declared: Dict[str, str] = {}
    data = raw
    if len(raw) >= 2 and _has_type_row(raw.iloc[0]):
        declared = {
            str(col): str(val).strip().upper()
            for col, val in raw.iloc[0].items()
            if not is_missing(val)
        }
        data = raw.iloc[1:].copy()

    id_col = data.columns[0]
    data = data.rename(columns={id_col: "sample_id"})
    data = data.set_index("sample_id")
    data.columns = [str(c) for c in data.columns]
    declared.pop(id_col, None)
    declared = {str(k): v for k, v in declared.items() if str(k) != "sample_id"}
    return data, declared


def _roman_token_to_stage(token: str) -> Optional[int]:
    token = str(token).strip().upper()
    if token in _ROMAN_TO_INT:
        return _ROMAN_TO_INT[token]
    # Handle compact TCGA tokens like STAGEII -> II
    if token.startswith("STAGE"):
        token = token[5:]
    return _ROMAN_TO_INT.get(token)


def _parse_stage_value(value) -> Optional[int]:
    if is_missing(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    text = re.sub(r"(?i)figo\s*", "", text).strip()

    compact = _COMPACT_TCGA_STAGE_RE.search(text)
    if compact:
        stage = _roman_token_to_stage(compact.group(1))
        if stage is not None:
            return stage

    # Roman numerals with optional substage suffix (IIIA, IIB, Stage I).
    for token in ("IV", "III", "II", "I"):
        if re.search(rf"(?<![A-Z]){token}(?:[A-Z]|$)", text, re.IGNORECASE):
            return _ROMAN_TO_INT[token]

    arabic = re.search(r"\b([1-4])[A-Z]?\b", text)
    if arabic:
        return int(arabic.group(1))

    return None


def harmonize_pathologic_stage(
    raw_series: pd.Series,
    source: str = "tcga",
    cancer: Optional[str] = None,
) -> pd.Series:
    """Map raw stage strings to ordinal stages 1-4; unresolvable -> NaN."""
    del source, cancer  # reserved for future cohort-specific rules
    mapped = raw_series.map(_parse_stage_value)
    return pd.Series(mapped, index=raw_series.index, dtype="Int64")


def harmonize_vital_status(
    raw_series: pd.Series,
    source: str = "tcga",
    cancer: Optional[str] = None,
) -> pd.Series:
    """Map raw vital-status values to 0=alive, 1=dead; unresolvable -> NaN."""
    del cancer

    def _map_one(value):
        if is_missing(value):
            return pd.NA
        if source.lower() == "tcga":
            try:
                iv = int(float(value))
                if iv in (0, 1):
                    return iv
            except (TypeError, ValueError):
                pass
            return pd.NA

        text = str(value).strip().lower()
        if text in {"0", "alive", "living", "live", "no", "false"}:
            return 0
        if text in {"1", "dead", "deceased", "yes", "true"}:
            return 1
        try:
            iv = int(float(value))
            if iv in (0, 1):
                return iv
        except (TypeError, ValueError):
            pass
        return pd.NA

    mapped = raw_series.map(_map_one)
    return pd.Series(mapped, index=raw_series.index, dtype="Int8")


#: Discrete-time survival horizons, in days, keyed by the years used in target
#: names such as ``discrete_time_3y``.
DISCRETE_TIME_HORIZON_DAYS: Dict[int, int] = {1: 365, 3: 1095, 5: 1825}


def discrete_time_horizon_days(target: str) -> Optional[int]:
    """Horizon in days for ``discrete_time_Ny`` targets, else ``None``."""
    if not target.startswith("discrete_time_"):
        return None
    suffix = target[len("discrete_time_") :]
    if not (suffix.endswith("y") and suffix[:-1].isdigit()):
        return None
    return DISCRETE_TIME_HORIZON_DAYS.get(int(suffix[:-1]))


def harmonize_discrete_time_survival(
    status: pd.Series,
    overall_survival: pd.Series,
    horizon_days: int,
    *,
    source: str = "tcga",
) -> pd.Series:
    """Binary death-by-horizon label (1 / 0 / NA).

    ``1`` if death is recorded on or before the horizon, ``0`` if follow-up
    extends beyond it, and NA when the patient was censored before the horizon so
    their status at that time is genuinely unknown. Dropping those patients rather
    than treating them as survivors is what makes this a survival label instead of
    a biased classification label.
    """
    status_h = harmonize_vital_status(status, source=source)
    os_days = pd.to_numeric(overall_survival, errors="coerce")
    horizon_days = int(horizon_days)
    label = pd.Series(pd.NA, index=status.index, dtype="Int64")
    label = label.where(~((status_h == 1) & (os_days <= horizon_days)), other=1)
    label = label.where(~(os_days > horizon_days), other=0)
    label = label.where(~((status_h == 0) & (os_days <= horizon_days)), other=pd.NA)
    return label.rename(f"discrete_time_{horizon_days}d")


def resolve_tcga_harmonized_target(
    clinical_df: pd.DataFrame,
    target: str,
) -> pd.Series:
    """Build a harmonized target series from a TCGA clinical dataframe (samples x attrs)."""
    if target == "status_h":
        if "status" not in clinical_df.columns:
            raise KeyError("TCGA clinical table missing 'status' column for status_h")
        return harmonize_vital_status(clinical_df["status"], source="tcga")
    horizon = discrete_time_horizon_days(target)
    if horizon is not None:
        missing = [c for c in ("status", "overall_survival") if c not in clinical_df.columns]
        if missing:
            raise KeyError(f"TCGA clinical table missing {missing} for {target}")
        return harmonize_discrete_time_survival(
            clinical_df["status"],
            clinical_df["overall_survival"],
            horizon,
            source="tcga",
        ).rename(target)
    if target == "pathologic_stage_h":
        # Some TCGA clinical exports (notably OV in this repo) omit stage
        # entirely. Mirror CPTAC: leave those samples unlabeled rather than
        # aborting a multi-project load.
        if "pathologic_stage" not in clinical_df.columns:
            logger.warning(
                "TCGA clinical table missing 'pathologic_stage'; marking "
                "%d samples as unlabeled for pathologic_stage_h",
                len(clinical_df),
            )
            return pd.Series(
                pd.NA, index=clinical_df.index, dtype="Int64", name=target
            )
        return harmonize_pathologic_stage(clinical_df["pathologic_stage"], source="tcga")
    raise ValueError(f"Unknown harmonized target: {target!r}")


def resolve_cptac_harmonized_target(
    clinical_df: pd.DataFrame,
    cancer: str,
    target: str,
) -> pd.Series:
    """Build a harmonized target series from a CPTAC clinical dataframe."""
    cancer = cancer.lower()
    if target == "status_h":
        col = CPTAC_STATUS_COLUMN.get(cancer)
        if col is None or col not in clinical_df.columns:
            return pd.Series(pd.NA, index=clinical_df.index, dtype="Int8", name=target)
        return harmonize_vital_status(clinical_df[col], source="cptac", cancer=cancer)
    if target == "pathologic_stage_h":
        col = CPTAC_STAGE_COLUMN.get(cancer)
        if col is None or col not in clinical_df.columns:
            return pd.Series(pd.NA, index=clinical_df.index, dtype="Int64", name=target)
        return harmonize_pathologic_stage(clinical_df[col], source="cptac", cancer=cancer)
    raise ValueError(f"Unknown harmonized target: {target!r}")
