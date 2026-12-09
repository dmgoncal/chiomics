"""Cell-level resume for experiment stages (tidy long results).

A cell is one trained unit (e.g. arm x cohort x regime x partition x fold).
Results are upserted cell by cell into ``results.parquet`` so an interrupted
stage resumes where it stopped. Cells that only produced an ``error`` row are
retried.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import pandas as pd

from experiments.common.results import append_results

logger = logging.getLogger(__name__)

DEFAULT_KEY_FIELDS: Tuple[str, ...] = ("arm", "cohort", "regime", "seed", "fold")


def results_path(stage_out: Path) -> Path:
    return Path(stage_out) / "results.parquet"


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON via a temp file + rename so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _norm(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def cell_key(
    row: Mapping[str, Any], key_fields: Sequence[str] = DEFAULT_KEY_FIELDS
) -> Tuple[str, ...]:
    """Stable string tuple identifying the cell a result row belongs to."""
    return tuple(_norm(row.get(field)) for field in key_fields)


def load_rows(stage_out: Path) -> List[Dict[str, Any]]:
    """Load existing rows (parquet preferred, CSV fallback); empty if none."""
    rp = results_path(stage_out)
    csv = rp.with_suffix(".csv")
    for path in (rp, csv):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        try:
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read %s (%s)", path, exc)
            continue
        return df.to_dict(orient="records")
    return []


def done_keys(
    rows: Iterable[Mapping[str, Any]], key_fields: Sequence[str] = DEFAULT_KEY_FIELDS
) -> Set[Tuple[str, ...]]:
    """Keys of cells with at least one non-error metric row."""
    return {
        cell_key(r, key_fields) for r in rows if str(r.get("metric", "")) != "error"
    }


class ResumableStage:
    """In-memory authoritative row store with per-cell checkpointing to disk."""

    def __init__(
        self,
        stage_out: Path,
        *,
        force: bool = False,
        key_fields: Sequence[str] = DEFAULT_KEY_FIELDS,
    ) -> None:
        self.stage_out = Path(stage_out)
        self.stage_out.mkdir(parents=True, exist_ok=True)
        self.key_fields = tuple(key_fields)
        self.rows: List[Dict[str, Any]] = [] if force else load_rows(self.stage_out)
        self.done: Set[Tuple[str, ...]] = done_keys(self.rows, self.key_fields)

    def is_done(self, **cell: Any) -> bool:
        return cell_key(cell, self.key_fields) in self.done

    def upsert(self, new_rows: Sequence[Mapping[str, Any]]) -> None:
        """Replace rows of the cells in *new_rows*, then rewrite results atomically."""
        if not new_rows:
            return
        keys = {cell_key(r, self.key_fields) for r in new_rows}
        self.rows = [r for r in self.rows if cell_key(r, self.key_fields) not in keys]
        self.rows.extend(dict(r) for r in new_rows)
        self.done -= keys
        self.done |= done_keys(new_rows, self.key_fields)
        self._write()

    def _write(self) -> None:
        # append_results writes atomically (temp file + os.replace).
        append_results(str(results_path(self.stage_out)), self.rows, overwrite=True)
