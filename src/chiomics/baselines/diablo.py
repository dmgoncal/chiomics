"""DIABLO / multiblock sPLS-DA supervised reference.

Prefers an R ``mixOmics::block.splsda`` bridge when ``Rscript`` + mixOmics are
available. Configuration follows the mixOmics DIABLO guidance for prediction:
off-diagonal design 0.1 (favour discrimination over between-block
correlation), sparse loadings (``keepX`` = 50 features per block and
component, fixed a priori rather than tuned on test data) and class calls by
the weighted vote over blocks (``WeightedVote``, max.dist). Probabilities for
AUC are the softmax of block-averaged prediction scores.

Falls back to a sklearn multiblock PCA+concat logistic probe clearly labeled
``diablo_proxy``, so results never silently claim a true DIABLO fit.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chiomics.baselines.prep import fold_preprocessed_blocks, labeled_indices_and_y
from chiomics.data.splits import neural_matched_fit_test_folds

logger = logging.getLogger(__name__)

# Timeout for one R fit; uncapped methylation can exceed it.
_DIABLO_RSCRIPT_TIMEOUT_S = 3600


def _metrics(y_true, proba, pred=None):
    """Class metrics from ``pred`` (default argmax); AUC from ``proba``."""
    if pred is None:
        pred = proba.argmax(axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    try:
        out["auc"] = float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
            if proba.shape[1] > 2
            else roc_auc_score(y_true, proba[:, 1])
        )
    except ValueError:
        out["auc"] = float("nan")
    return out


def _has_mixomics() -> bool:
    if shutil.which("Rscript") is None:
        return False
    try:
        proc = subprocess.run(
            ["Rscript", "-e", "suppressPackageStartupMessages(library(mixOmics))"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def evaluate_diablo(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
    model_seed: Optional[int] = None,
    max_features_per_omic: int = 0,
    fold_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    val_ratio: float = 0.25,
) -> List[Dict[str, Any]]:
    """Evaluate DIABLO (or a disclosed proxy) under stratified CV.

    Uses neural-matched train-only fit indices when ``fold_splits`` is omitted.
    """
    labeled_idx, y = labeled_indices_and_y(data)
    init_seed = int(model_seed) if model_seed is not None else int(seed)
    if fold_splits is None:
        try:
            fold_splits = neural_matched_fit_test_folds(
                y, n_folds=n_folds, partition_seed=int(seed), val_ratio=float(val_ratio)
            )
        except RuntimeError:
            return []

    arm = "diablo" if _has_mixomics() else "diablo_proxy"
    if arm == "diablo_proxy":
        logger.warning(
            "mixOmics/Rscript unavailable — using multiblock PCA+logit proxy "
            "labeled diablo_proxy (not true DIABLO)."
        )

    rows: List[Dict[str, Any]] = []

    for fold_idx, (tr, te) in enumerate(fold_splits):
        tr = np.asarray(tr, dtype=int)
        te = np.asarray(te, dtype=int)
        blocks = fold_preprocessed_blocks(
            data,
            layers,
            labeled_idx=labeled_idx,
            train_pos=tr,
            max_features_per_omic=max_features_per_omic,
        )
        pred = None
        if arm == "diablo":
            try:
                proba, pred = _run_mixomics_block_splsda(
                    blocks, y, tr, te, layers, init_seed
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("DIABLO R bridge failed (%s); using proxy fold", exc)
                proba = _proxy_predict(blocks, y, tr, te, init_seed)
                pred = None
                arm_fold = "diablo_proxy"
            else:
                arm_fold = "diablo"
        else:
            proba = _proxy_predict(blocks, y, tr, te, init_seed)
            arm_fold = arm
        metrics = _metrics(y[te], proba, pred)
        for metric, value in metrics.items():
            rows.append(
                {
                    "arm": arm_fold,
                    "fold": fold_idx,
                    "seed": int(seed),
                    "model_seed": init_seed,
                    "partition_seed": int(seed),
                    "metric": metric,
                    "value": value,
                    "n": int(len(te)),
                }
            )
    return rows


def _proxy_predict(blocks, y, tr, te, seed):
    x_tr = np.concatenate([b[tr] for b in blocks], axis=1)
    x_te = np.concatenate([b[te] for b in blocks], axis=1)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500, random_state=seed),
    )
    clf.fit(x_tr, y[tr])
    return clf.predict_proba(x_te)


DIABLO_DESIGN_OFFDIAG = 0.1
DIABLO_KEEPX = 50


def _run_mixomics_block_splsda(
    blocks, y, tr, te, layers, seed
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit mixOmics::block.splsda in a temp dir.

    Returns ``(proba, pred)`` for the test rows: ``proba`` on the global class
    axis (softmax of block-averaged scores), ``pred`` the WeightedVote class.
    """
    n_classes = int(np.max(y)) + 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mod, block in zip(layers, blocks):
            pd.DataFrame(block[tr]).to_csv(root / f"train_{mod}.csv", index=False)
            pd.DataFrame(block[te]).to_csv(root / f"test_{mod}.csv", index=False)
        pd.Series(y[tr], name="y").to_csv(root / "y_train.csv", index=False)
        script = root / "fit.R"
        layer_list = ",".join(f"'{m}'" for m in layers)
        script.write_text(
            f"""
suppressPackageStartupMessages(library(mixOmics))
set.seed({int(seed)})
root <- '{root}'
layers <- c({layer_list})
X <- lapply(layers, function(m) as.matrix(read.csv(file.path(root, paste0('train_', m, '.csv')))))
names(X) <- layers
Xte <- lapply(layers, function(m) as.matrix(read.csv(file.path(root, paste0('test_', m, '.csv')))))
names(Xte) <- layers
Y <- factor(read.csv(file.path(root, 'y_train.csv'))$y)
# Drop zero / near-zero variance train columns and align test (TCGA RNA-seq folds).
for (m in layers) {{
  v <- apply(X[[m]], 2, var, na.rm=TRUE)
  keep <- which(is.finite(v) & v > 0)
  X[[m]] <- X[[m]][, keep, drop=FALSE]
  Xte[[m]] <- Xte[[m]][, keep, drop=FALSE]
  nzv <- tryCatch(nearZeroVar(X[[m]]), error=function(e) NULL)
  pos <- if (is.null(nzv)) integer(0) else if (is.list(nzv)) nzv$Position else nzv
  if (length(pos) > 0L) {{
    X[[m]] <- X[[m]][, -pos, drop=FALSE]
    Xte[[m]] <- Xte[[m]][, -pos, drop=FALSE]
  }}
  if (ncol(X[[m]]) < 2L) stop(paste('Too few variable features in block', m))
}}
design <- matrix({float(DIABLO_DESIGN_OFFDIAG)}, length(layers), length(layers))
diag(design) <- 0
ncomp <- min(5, length(unique(Y)) - 1L, nrow(X[[1]]) - 1L)
ncomp <- max(1L, as.integer(ncomp))
keepX <- setNames(
  lapply(layers, function(m) rep(min({int(DIABLO_KEEPX)}L, ncol(X[[m]])), ncomp)),
  layers
)
model <- block.splsda(X, Y, ncomp=ncomp, design=design, keepX=keepX)
pr <- predict(model, newdata=Xte)
# Block-averaged scores at the fitted ncomp -> softmax probabilities (AUC).
scores <- Reduce('+', lapply(pr$predict, function(a) a[,,ncomp])) / length(layers)
probs <- exp(scores - apply(scores, 1, max))
probs <- probs / rowSums(probs)
write.csv(probs, file.path(root, 'proba.csv'), row.names=FALSE)
# Class call: weighted vote across blocks (max.dist), mixOmics' recommendation.
cls <- as.character(pr$WeightedVote$max.dist[, ncomp])
write.csv(data.frame(cls=cls), file.path(root, 'cls.csv'), row.names=FALSE)
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["Rscript", str(script)],
            capture_output=True,
            text=True,
            timeout=_DIABLO_RSCRIPT_TIMEOUT_S,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-2000:])
        prob_df = pd.read_csv(root / "proba.csv")
        cls = pd.read_csv(root / "cls.csv")["cls"]
    # Map R factor-level columns ("X0", "0", ...) onto the global class axis.
    proba = np.zeros((len(te), n_classes), dtype=float)
    for col in prob_df.columns:
        label = int(str(col).lstrip("X"))
        if 0 <= label < n_classes:
            proba[:, label] = prob_df[col].to_numpy(dtype=float)
    pred = proba.argmax(axis=1)
    vote = pd.to_numeric(cls, errors="coerce").to_numpy()
    ok = np.isfinite(vote)
    # A tied / undefined vote (NA) falls back to the averaged-score argmax.
    pred[ok] = vote[ok].astype(int)
    return proba, pred
