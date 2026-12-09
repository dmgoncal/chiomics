"""Epoch callbacks that keep the weights of the best epoch for a selection metric."""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, Optional


logger = logging.getLogger(__name__)


def report_val_head_f1(
    val_metrics: Dict[str, Any],
    model: Any,
    val_loader: Any,
    device: Any,
) -> float:
    """Validation head F1 / C-index (binary F1, macro-F1, or survival C-index)."""
    from chiomics.learning.evaluate import evaluate_model_head

    task_type = "binary"
    if isinstance(val_metrics, dict):
        task_type = val_metrics.get("_task_type", "binary")
    try:
        metrics = evaluate_model_head(model, val_loader, device, task_type=task_type)
    except Exception:
        logger.exception("Per-epoch validation head eval failed.")
        return float("nan")
    return float(metrics.get("head_f1", float("nan")))


def make_report_val_head_metric(task_type: str = "binary"):
    """Build a report_fn closed over ``task_type`` for Selection/Pruning callbacks."""

    def _report(val_metrics, model, val_loader, device) -> float:
        metrics_dict = dict(val_metrics or {})
        metrics_dict["_task_type"] = task_type
        return report_val_head_f1(metrics_dict, model, val_loader, device)

    return _report


class SelectionCallback:
    """Track the best model weights according to a scalar report function.

    ``run_single_fold`` restores ``best_state_dict`` before evaluation.
    """

    def __init__(
        self,
        report_value_fn: Callable[[Dict[str, Any], Any, Any, Any], float],
        *,
        direction: str = "maximize",
        skip_nonfinite: bool = True,
        min_epoch: int = 0,
    ) -> None:
        if direction not in ("maximize", "minimize"):
            raise ValueError(f"direction must be 'maximize' or 'minimize', got {direction!r}")
        self.report_value_fn = report_value_fn
        self.direction = direction
        self.skip_nonfinite = skip_nonfinite
        # Epochs (0-based) before min_epoch are never selected; run_single_fold sets
        # it from the early-stopping warmup with --selection_respect_warmup.
        self.min_epoch = int(min_epoch)
        self.best_value: float = float("-inf") if direction == "maximize" else float("inf")
        self.best_epoch: int = -1
        self.best_state_dict: Optional[Dict[str, Any]] = None

    def __call__(self, epoch, model, val_loader, device, train_metrics, val_metrics):
        if int(epoch) < self.min_epoch:
            return
        value = self.report_value_fn(val_metrics, model, val_loader, device)
        if value is None or not math.isfinite(float(value)):
            if self.skip_nonfinite:
                logger.warning(
                    "SelectionCallback: non-finite value at epoch %s; skipping.",
                    epoch,
                )
                return
            value = float("nan")
        value = float(value)

        is_better = (
            value > self.best_value if self.direction == "maximize" else value < self.best_value
        )
        if is_better:
            self.best_value = value
            self.best_epoch = int(epoch)
            self.best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }


def make_val_f1_selection_callback(task_type: str = "binary") -> SelectionCallback:
    """Callback that restores the epoch with best validation head F1 / C-index."""
    return SelectionCallback(make_report_val_head_metric(task_type), direction="maximize")


def report_val_cls_loss(
    val_metrics: Dict[str, Any],
    model: Any,
    val_loader: Any,
    device: Any,
) -> float:
    """Validation task loss (CE / Cox) from the epoch metrics dict."""
    if not isinstance(val_metrics, dict):
        return float("nan")
    if "cls_raw" in val_metrics and val_metrics["cls_raw"] is not None:
        try:
            return float(val_metrics["cls_raw"])
        except (TypeError, ValueError):
            pass
    try:
        return float(val_metrics.get("cls", float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def make_val_cls_selection_callback() -> SelectionCallback:
    """Callback that restores the epoch with lowest validation task loss."""
    return SelectionCallback(report_val_cls_loss, direction="minimize")
