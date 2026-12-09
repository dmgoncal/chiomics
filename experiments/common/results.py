"""Tidy results rows, atomic persistence and Holm adjustment."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import pandas as pd

RESULTS_SCHEMA: List[str] = [
    "paper",
    "experiment",
    "arm",
    "family",
    "fusion",
    "cohort",
    "regime",
    "endpoint",
    "fold",
    "seed",
    "metric",
    "value",
    "n",
    "n_events",
    "baseline_value",
    "split_seed",
    "model_seed",
    "partition_seed",
    "task_loss_type",
    "config_id",
    "fallback_flag",
    "best_epoch",
    "epochs_ran",
    "stopped_early",
]


def tidy_row(**kwargs: Any) -> Dict[str, Any]:
    """A results row with every schema column (missing values are None)."""
    return {key: kwargs.get(key, None) for key in RESULTS_SCHEMA}


def _atomic_write(path: str, write: Any) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def append_results(
    path: str,
    rows: Union[Sequence[Mapping[str, Any]], pd.DataFrame],
    *,
    overwrite: bool = False,
) -> str:
    """Write tidy rows to *path* (parquet, or a CSV sibling without pyarrow).

    ``overwrite=True`` replaces existing rows instead of appending. Writes are
    atomic, so an interrupted job leaves the previous file intact.
    """
    if isinstance(rows, pd.DataFrame):
        new_df = rows.copy()
    else:
        new_df = pd.DataFrame([tidy_row(**dict(r)) for r in rows])
    for col in RESULTS_SCHEMA:
        if col not in new_df.columns:
            new_df[col] = None
    new_df = new_df[RESULTS_SCHEMA]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    use_parquet = str(path).lower().endswith(".parquet")
    csv_sibling = os.path.splitext(path)[0] + ".csv"

    existing: Optional[pd.DataFrame] = None
    if not overwrite and os.path.isfile(path):
        try:
            existing = pd.read_parquet(path) if use_parquet else pd.read_csv(path)
        except Exception:  # noqa: BLE001
            existing = pd.read_csv(path)
    if existing is not None and not existing.empty:
        for col in RESULTS_SCHEMA:
            if col not in existing.columns:
                existing[col] = None
        combined = pd.concat([existing[RESULTS_SCHEMA], new_df], ignore_index=True)
    else:
        combined = new_df

    if use_parquet:
        try:
            _atomic_write(path, lambda tmp: combined.to_parquet(tmp, index=False))
            written, other = path, csv_sibling
        except Exception:  # noqa: BLE001
            _atomic_write(csv_sibling, lambda tmp: combined.to_csv(tmp, index=False))
            written, other = csv_sibling, path
    else:
        _atomic_write(path, lambda tmp: combined.to_csv(tmp, index=False))
        written, other = path, csv_sibling
    # A stale sibling in the other format would otherwise still be read.
    if overwrite and other != written and os.path.isfile(other):
        os.remove(other)
    return written


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, in input order."""
    raw = [float(p) for p in p_values]
    m = len(raw)
    order = sorted(range(m), key=lambda i: raw[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, raw[idx] * (m - rank)))
        adjusted[idx] = running
    return adjusted
