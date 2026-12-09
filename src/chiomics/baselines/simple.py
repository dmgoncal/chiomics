"""Simple references: concatenation + logistic, PCA + logistic, random forest, late fusion."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chiomics.baselines.prep import fold_preprocessed_blocks, labeled_indices_and_y
from chiomics.data.splits import neural_matched_fit_test_folds

# Inner-CV grid for the l2 logistic C, selected on the fit indices only.
_LOGIT_CS = (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0)
LOGIT_MAX_ITER = 10_000


def probabilistic_class_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Secondary calibration / imbalance metrics from class probabilities.

    Returns ``log_loss``, multiclass one-hot ``brier``, and ``balanced_accuracy``.
    Missing or ill-posed inputs yield NaNs rather than raising.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float)
    out = {
        "log_loss": float("nan"),
        "brier": float("nan"),
        "balanced_accuracy": float("nan"),
    }
    if y_true.size == 0:
        return out

    if y_prob.ndim == 1:
        p1 = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
        y_hat = (p1 >= 0.5).astype(int)
        proba_2 = np.column_stack([1.0 - p1, p1])
        try:
            out["log_loss"] = float(log_loss(y_true, proba_2, labels=[0, 1]))
        except ValueError:
            pass
        y_oh = np.eye(2, dtype=float)[np.clip(y_true, 0, 1)]
        out["brier"] = float(np.mean(np.sum((proba_2 - y_oh) ** 2, axis=1)))
        try:
            out["balanced_accuracy"] = float(
                balanced_accuracy_score(y_true, y_hat)
            )
        except ValueError:
            pass
        return out

    if y_prob.ndim != 2 or y_prob.shape[0] != y_true.size:
        return out

    n_classes = int(y_prob.shape[1])
    proba = np.clip(y_prob, 1e-7, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    y_hat = proba.argmax(axis=1)
    labels = list(range(n_classes))
    try:
        out["log_loss"] = float(log_loss(y_true, proba, labels=labels))
    except ValueError:
        pass
    y_clip = np.clip(y_true, 0, n_classes - 1)
    y_oh = np.eye(n_classes, dtype=float)[y_clip]
    out["brier"] = float(np.mean(np.sum((proba - y_oh) ** 2, axis=1)))
    try:
        out["balanced_accuracy"] = float(
            balanced_accuracy_score(y_true, y_hat)
        )
    except ValueError:
        pass
    return out


def _metrics(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
    pred = proba.argmax(axis=1) if proba.ndim == 2 else (proba >= 0.5).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    try:
        if proba.ndim == 1 or proba.shape[1] == 2:
            scores = proba if proba.ndim == 1 else proba[:, 1]
            out["auc"] = float(roc_auc_score(y_true, scores))
        else:
            out["auc"] = float(
                roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
            )
    except ValueError:
        out["auc"] = float("nan")
    out.update(probabilistic_class_metrics(y_true, proba))
    return out


def modality_presence(
    data: Mapping[str, Any],
    layers: Sequence[str],
    labeled_idx: np.ndarray,
) -> np.ndarray:
    """``[n_labeled, n_modalities]`` bool: the patient has any value in the block."""
    return np.stack(
        [
            np.asarray(data[m].iloc[labeled_idx].notna().any(axis=1), dtype=bool)
            for m in layers
        ],
        axis=1,
    )


def _inner_cv(y_fit: np.ndarray, max_splits: int = 3) -> int:
    counts = np.bincount(np.asarray(y_fit, dtype=int))
    counts = counts[counts > 0]
    if counts.size < 2:
        return 0
    return int(min(max_splits, int(np.min(counts))))


def _make_logit(random_state: int, y_fit: np.ndarray, cs: Optional[Sequence[float]] = None):
    """l2 logistic with inner CV on C when every class has at least two fit patients."""
    n_splits = _inner_cv(y_fit)
    if n_splits >= 2:
        return LogisticRegressionCV(
            Cs=list(cs if cs is not None else _LOGIT_CS),
            cv=StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            ),
            scoring="neg_log_loss",
            max_iter=LOGIT_MAX_ITER,
            random_state=random_state,
            solver="lbfgs",
            n_jobs=-1,
            l1_ratios=(0.0,),
        )
    return LogisticRegression(max_iter=LOGIT_MAX_ITER, random_state=random_state)


def _align_proba(
    proba: np.ndarray,
    classes: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Map estimator ``predict_proba`` columns onto a global class axis."""
    out = np.zeros((proba.shape[0], n_classes), dtype=float)
    for col, cls in enumerate(np.asarray(classes, dtype=int)):
        if 0 <= int(cls) < n_classes:
            out[:, int(cls)] = proba[:, col]
    row_sums = out.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    return out / row_sums


def _estimator_classes(model: Any, n_cols: int) -> np.ndarray:
    """Best-effort class labels from a sklearn estimator or pipeline."""
    if hasattr(model, "classes_"):
        return np.asarray(model.classes_)
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "classes_"):
                return np.asarray(step.classes_)
    try:
        last = model[-1]
        if hasattr(last, "classes_"):
            return np.asarray(last.classes_)
    except (TypeError, KeyError, IndexError):
        pass
    return np.arange(n_cols)


def _emit_rows(
    rows: List[Dict[str, Any]],
    *,
    arm: str,
    fold_idx: int,
    seed: int,
    init_seed: int,
    y_te: np.ndarray,
    proba: np.ndarray,
) -> None:
    metrics = _metrics(y_te, proba)
    for metric, value in metrics.items():
        rows.append(
            {
                "arm": arm,
                "fold": fold_idx,
                "seed": int(seed),
                "model_seed": init_seed,
                "partition_seed": int(seed),
                "metric": metric,
                "value": value,
                "n": int(len(y_te)),
            }
        )


def evaluate_simple_baselines(
    data: Mapping[str, Any],
    layers: Sequence[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
    model_seed: Optional[int] = None,
    max_features_per_omic: int = 0,
    fold_splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    val_ratio: float = 0.25,
    logit_cs: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Simple references on the neural models' fit/test splits.

    Logistic arms tune ``C`` by inner CV on the fit indices (``logit_cs`` replaces
    the grid). ``late_fusion_avg`` fits one logistic model per modality on the fit
    patients that have it and averages test probabilities over the modalities each
    test patient has. Early-fusion arms see missing blocks as zeros after
    standardisation (mean imputation).

    ``fold_splits`` is ``[(fit_pos, test_pos), ...]`` into the labelled array;
    by default it is built from ``seed`` (the partition seed). ``model_seed`` sets
    the estimators' ``random_state`` (default ``seed``).
    """
    labeled_idx, y = labeled_indices_and_y(data)
    if len(np.unique(y)) < 2 or len(y) < 10:
        return []
    init_seed = int(model_seed) if model_seed is not None else int(seed)
    n_classes = int(np.max(y)) + 1
    if fold_splits is None:
        try:
            fold_splits = neural_matched_fit_test_folds(
                y, n_folds=n_folds, partition_seed=int(seed), val_ratio=float(val_ratio)
            )
        except RuntimeError:
            return []
    present = modality_presence(data, layers, labeled_idx)
    rows: List[Dict[str, Any]] = []
    for fold_idx, (fit_pos, te) in enumerate(fold_splits):
        fit_pos = np.asarray(fit_pos, dtype=int)
        te = np.asarray(te, dtype=int)
        blocks = fold_preprocessed_blocks(
            data,
            layers,
            labeled_idx=labeled_idx,
            train_pos=fit_pos,
            max_features_per_omic=max_features_per_omic,
        )
        x = np.concatenate(blocks, axis=1)
        y_fit = y[fit_pos]
        y_te = y[te]
        n_pca = int(min(32, x.shape[1], max(1, len(fit_pos) - 1)))
        models = {
            "concat_logit": make_pipeline(
                StandardScaler(),
                _make_logit(init_seed, y_fit, logit_cs),
            ),
            "pca_logit": make_pipeline(
                StandardScaler(),
                PCA(n_components=n_pca, random_state=init_seed),
                _make_logit(init_seed, y_fit, logit_cs),
            ),
            "concat_rf": RandomForestClassifier(
                n_estimators=200, random_state=init_seed, n_jobs=-1
            ),
        }
        for name, model in models.items():
            model.fit(x[fit_pos], y_fit)
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(x[te])
                proba = _align_proba(
                    proba, _estimator_classes(model, proba.shape[1]), n_classes
                )
            else:
                pred = model.predict(x[te])
                proba = np.zeros((len(te), n_classes))
                proba[np.arange(len(te)), pred] = 1.0
            _emit_rows(
                rows,
                arm=name,
                fold_idx=fold_idx,
                seed=seed,
                init_seed=init_seed,
                y_te=y_te,
                proba=proba,
            )

        # Late fusion over the modalities each patient has (no imputation).
        if len(blocks) >= 1:
            num = np.zeros((len(te), n_classes), dtype=float)
            cnt = np.zeros((len(te), 1), dtype=float)
            for j, block in enumerate(blocks):
                fit_m = fit_pos[present[fit_pos, j]]
                if len(np.unique(y[fit_m])) < 2:
                    continue
                clf = make_pipeline(
                    StandardScaler(),
                    _make_logit(init_seed, y[fit_m], logit_cs),
                )
                clf.fit(block[fit_m], y[fit_m])
                proba_m = _align_proba(
                    clf.predict_proba(block[te]),
                    _estimator_classes(clf, n_classes),
                    n_classes,
                )
                has = present[te, j][:, None].astype(float)
                num += proba_m * has
                cnt += has
            if cnt.sum() > 0:
                # A test patient with no usable modality gets a uniform vote.
                late_proba = np.where(
                    cnt > 0, num / np.maximum(cnt, 1.0), 1.0 / n_classes
                )
                _emit_rows(
                    rows,
                    arm="late_fusion_avg",
                    fold_idx=fold_idx,
                    seed=seed,
                    init_seed=init_seed,
                    y_te=y_te,
                    proba=late_proba,
                )
    return rows
