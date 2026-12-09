"""Parameter counts and GPU timing."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def capacity_report(model: nn.Module) -> Dict[str, Any]:
    """Parameter counts split into fusion vs rest when possible."""
    total = count_trainable_parameters(model)
    fusion_n = 0
    xvae = getattr(model, "xvae", model)
    fuser = getattr(xvae, "fuser", None)
    if fuser is not None:
        fusion_n = count_trainable_parameters(fuser)
    head = getattr(model, "predictive_head", None)
    head_n = count_trainable_parameters(head) if head is not None else 0
    return {
        "n_params_total": total,
        "n_params_fusion": fusion_n,
        "n_params_backbone": total - fusion_n,
        "n_params_head": head_n,
    }


class CudaTimer:
    """Simple wall-clock (+ optional CUDA peak memory) context helper."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device
        self.elapsed_s: float = float("nan")
        self.peak_mem_bytes: Optional[int] = None
        self._t0 = 0.0

    def __enter__(self) -> "CudaTimer":
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            self.peak_mem_bytes = int(torch.cuda.max_memory_allocated(self.device))
        self.elapsed_s = float(time.perf_counter() - self._t0)
