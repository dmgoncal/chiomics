"""Provenance manifest written next to each stage's results."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def _package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in ("torch", "sklearn", "numpy", "pandas"):
        try:
            versions[name] = getattr(__import__(name), "__version__", None)
        except Exception:  # noqa: BLE001
            versions[name] = None
    return versions


def build_manifest(
    paper: str,
    experiment: str,
    config_dict: Dict[str, Any],
    cohorts: Sequence[str],
    modalities: Sequence[str],
    endpoint: str,
    seeds: Sequence[int],
    folds: Sequence[int],
) -> Dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "paper": paper,
        "experiment": experiment,
        "config": dict(config_dict),
        "cohorts": list(cohorts),
        "modalities": list(modalities),
        "endpoint": endpoint,
        "seeds": list(seeds),
        "folds": list(folds),
        "git_sha": _git("rev-parse", "HEAD") or None,
        "git_dirty": None if status is None else bool(status),
        "package_versions": _package_versions(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def write_manifest(path: str, manifest: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    os.replace(tmp, path)
    return path
