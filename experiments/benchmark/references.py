"""External references on the neural models' splits.

For every fold, DIABLO and MOFA+ hyperparameters are selected by macro-F1 on the
neural models' validation split, and models are fitted on the fit indices only.
DIABLO selects ``keepX``, the number of components and the class-call distance.
MOFA+ receives absent assays as missing values, and fit, validation and test
patients get factors from the same projection (posterior mean given W and Tau over
the patient's assays). Selection never sees the test split.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chiomics.baselines import simple as simple_mod
from chiomics.data.splits import labeled_outer_folds, train_val_positions

DIABLO_DESIGN_OFFDIAG = 0.1
DIABLO_KEEPX_GRID: Tuple[int, ...] = (10, 25, 50, 100)
# Order breaks ties on validation macro-F1 (then fewer components, smaller keepX).
DIABLO_DISTANCES: Tuple[str, ...] = ("centroids.dist", "mahalanobis.dist", "max.dist")
DIABLO_TIMEOUT_S = 3600
MOFA_FACTOR_GRID: Tuple[int, ...] = (10, 25)
MOFA_MAX_ITER = 500
# Logistic C grid of the benchmark (the framework default is wider).
LOGIT_CS: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)

Split = Tuple[np.ndarray, np.ndarray, np.ndarray]


def fit_val_test_folds(
    y: np.ndarray, n_folds: int, partition_seed: int, val_ratio: float = 0.25
) -> List[Split]:
    """``[(fit, val, test), ...]``: exactly the neural models' splits."""
    out: List[Split] = []
    folds = labeled_outer_folds(y, n_folds=n_folds, partition_seed=partition_seed)
    for fold, (trainval, test) in enumerate(folds):
        fit, val = train_val_positions(
            trainval, y, val_ratio=val_ratio, partition_seed=partition_seed, fold=fold
        )
        out.append((fit, val, test))
    return out


def _f1(y_true, pred) -> float:
    return float(f1_score(y_true, pred, average="macro", zero_division=0))


def _logit(seed: int, y_fit: np.ndarray):
    """l2 logistic with inner CV on C."""
    n_splits = simple_mod._inner_cv(y_fit)
    if n_splits < 2:
        raise ValueError("Every class needs at least two fitting patients")
    return make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            Cs=list(LOGIT_CS),
            cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed),
            scoring="neg_log_loss", max_iter=simple_mod.LOGIT_MAX_ITER, random_state=seed,
            solver="lbfgs", n_jobs=1,
        ),
    )


# ---- DIABLO -----------------------------------------------------------------
_R_SCRIPT = """
suppressPackageStartupMessages(library(mixOmics))
set.seed(@SEED@)
root <- '@ROOT@'
layers <- c(@LAYERS@)
rd <- function(p, m) as.matrix(read.csv(file.path(root, paste0(p, '_', m, '.csv'))))
X <- lapply(layers, function(m) rd('fit', m)); names(X) <- layers
N <- lapply(layers, function(m) rd('new', m)); names(N) <- layers
Y <- factor(read.csv(file.path(root, 'y_fit.csv'))$y)
K <- length(levels(Y))
for (m in layers) {
  v <- apply(X[[m]], 2, var, na.rm=TRUE)
  keep <- which(is.finite(v) & v > 0)
  X[[m]] <- X[[m]][, keep, drop=FALSE]; N[[m]] <- N[[m]][, keep, drop=FALSE]
}
design <- matrix(@DESIGN@, length(layers), length(layers)); diag(design) <- 0
ncomp <- max(1L, min(K, nrow(X[[1]]) - 1L))
out <- list()
scores <- list()
for (kx in c(@KEEPX@)) {
  keepX <- setNames(lapply(layers, function(m) rep(min(kx, ncol(X[[m]])), ncomp)), layers)
  fit <- block.splsda(X, Y, ncomp=ncomp, design=design, keepX=keepX)
  pr <- predict(fit, newdata=N)
  for (d in c('centroids.dist', 'mahalanobis.dist', 'max.dist')) for (h in seq_len(ncomp)) {
    vote <- as.character(pr$WeightedVote[[d]][, h])
    out[[length(out) + 1]] <- data.frame(keepx=kx, ncomp=h, dist=d,
                                         row=seq_along(vote), pred=vote)
  }
  for (h in seq_len(ncomp)) {
    s <- as.data.frame(pr$AveragedPredict[, , h]); colnames(s) <- paste0('c', levels(Y))
    scores[[length(scores) + 1]] <- cbind(keepx=kx, ncomp=h, row=seq_len(nrow(s)), s)
  }
}
write.csv(do.call(rbind, out), file.path(root, 'pred.csv'), row.names=FALSE)
write.csv(do.call(rbind, scores), file.path(root, 'scores.csv'), row.names=FALSE)
"""


def select_diablo_setting(
    preds: pd.DataFrame, y_val: np.ndarray, n_val: int, n_classes: int
) -> Tuple[int, int, str, float]:
    """Best ``(keepx, ncomp, dist)`` by validation macro-F1.

    ``preds`` holds one row per (keepx, ncomp, dist, row); rows 1..n_val are the
    validation patients. Undefined votes count as errors. Ties go to the earlier
    distance, then fewer components, then smaller keepX.
    """
    best: Tuple[float, int, int, str] = (-1.0, 0, 0, "")
    order = {d: i for i, d in enumerate(DIABLO_DISTANCES)}
    val = preds[preds["row"] <= n_val]
    groups = {k: g.sort_values("row") for k, g in val.groupby(["keepx", "ncomp", "dist"])}
    for keepx, ncomp, dist in sorted(groups, key=lambda k: (order[k[2]], k[1], k[0])):
        vote = pd.to_numeric(groups[(keepx, ncomp, dist)]["pred"], errors="coerce")
        score = _f1(y_val, vote.fillna(n_classes).to_numpy().astype(int))
        if score > best[0] + 1e-12:
            best = (score, int(keepx), int(ncomp), str(dist))
    return best[1], best[2], best[3], best[0]


def _fit_predict_diablo(
    blocks: Sequence[np.ndarray], y: np.ndarray, split: Split, layers: Sequence[str],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fit, val, test = split
    new = np.concatenate([val, test])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mod, block in zip(layers, blocks):
            pd.DataFrame(block[fit]).to_csv(root / f"fit_{mod}.csv", index=False)
            pd.DataFrame(block[new]).to_csv(root / f"new_{mod}.csv", index=False)
        pd.Series(y[fit], name="y").to_csv(root / "y_fit.csv", index=False)
        script = _R_SCRIPT
        for key, value in {
            "@SEED@": str(int(seed)),
            "@ROOT@": str(root),
            "@LAYERS@": ",".join(f"'{m}'" for m in layers),
            "@DESIGN@": str(DIABLO_DESIGN_OFFDIAG),
            "@KEEPX@": ",".join(str(k) for k in DIABLO_KEEPX_GRID),
        }.items():
            script = script.replace(key, value)
        (root / "fit.R").write_text(script, encoding="utf-8")
        proc = subprocess.run(
            ["Rscript", str(root / "fit.R")], capture_output=True, text=True,
            timeout=DIABLO_TIMEOUT_S,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-2000:])
        return pd.read_csv(root / "pred.csv"), pd.read_csv(root / "scores.csv")


def diablo_fold(
    blocks: Sequence[np.ndarray], y: np.ndarray, split: Split, layers: Sequence[str],
    *, seed: int,
) -> Dict[str, Any]:
    """Test predictions of DIABLO at the validation-selected setting."""
    _, val, test = split
    n_classes = int(np.max(y)) + 1
    preds, scores = _fit_predict_diablo(blocks, y, split, layers, seed)
    keepx, ncomp, dist, val_f1 = select_diablo_setting(preds, y[val], len(val), n_classes)
    chosen = preds[(preds["keepx"] == keepx) & (preds["ncomp"] == ncomp)
                   & (preds["dist"] == dist) & (preds["row"] > len(val))]
    vote = pd.to_numeric(chosen.sort_values("row")["pred"], errors="coerce").to_numpy()
    s = scores[(scores["keepx"] == keepx) & (scores["ncomp"] == ncomp)
               & (scores["row"] > len(val))].sort_values("row")
    raw = np.full((len(test), n_classes), -np.inf)
    for col in s.columns:
        if col.startswith("c") and col[1:].isdigit():
            raw[:, int(col[1:])] = s[col].to_numpy(dtype=float)
    shifted = raw - raw.max(axis=1, keepdims=True)
    proba = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    # A tied / undefined vote (NA) falls back to the averaged-score argmax.
    pred = np.where(np.isfinite(vote), vote, proba.argmax(axis=1)).astype(int)
    return {"pred": pred, "proba": proba, "val_f1": val_f1,
            "setting": f"keepx={keepx},ncomp={ncomp},dist={dist}"}


# ---- MOFA+ ------------------------------------------------------------------
def _fit_mofa(views: Sequence[np.ndarray], n_factors: int, seed: int):
    """Fit MOFA+; return ``(W, tau)`` per view as arrays (features x K) / (features,)."""
    from mofapy2.run.entry_point import entry_point

    with contextlib.redirect_stdout(io.StringIO()):  # mofapy2 prints a banner per fit
        ent = _run_mofa(entry_point(), views, n_factors, seed)
    nodes = ent.model.nodes
    w = [np.asarray(v["E"], dtype=float) for v in nodes["W"].getExpectations()]
    tau = [np.nanmax(np.asarray(t["E"], dtype=float), axis=0)
           for t in nodes["Tau"].getExpectations()]
    return w, tau


def _run_mofa(ent, views: Sequence[np.ndarray], n_factors: int, seed: int):
    ent.set_data_options(scale_views=False)  # views are centred and scaled by the caller
    ent.set_data_matrix([[v.copy()] for v in views], likelihoods=["gaussian"] * len(views))
    ent.set_model_options(factors=int(n_factors), spikeslab_weights=True)
    ent.set_train_options(seed=int(seed), convergence_mode="medium", iter=MOFA_MAX_ITER,
                          verbose=False, quiet=True)
    ent.build()
    ent.run()
    return ent


def project_factors(
    views: Sequence[np.ndarray], present: np.ndarray, w: Sequence[np.ndarray],
    tau: Sequence[np.ndarray],
) -> np.ndarray:
    """Posterior-mean factors from the assays each patient has.

    ``views`` are complete arrays (rows of absent assays are ignored), ``present``
    is ``[n, n_views]``. Patients sharing a presence pattern are solved together.
    """
    k = w[0].shape[1]
    n = present.shape[0]
    z = np.zeros((n, k))
    for pattern in np.unique(present, axis=0):
        rows = np.flatnonzero((present == pattern).all(axis=1))
        precision = np.eye(k)
        b = np.zeros((len(rows), k))
        for v, has in enumerate(pattern):
            if not has:
                continue
            wt = w[v] * tau[v][:, None]
            precision = precision + wt.T @ w[v]
            b += views[v][rows] @ wt
        z[rows] = np.linalg.solve(precision, b.T).T
    return z


def mofa_fold(
    blocks: Sequence[np.ndarray], present: np.ndarray, y: np.ndarray, split: Split, *,
    seed: int,
) -> Dict[str, Any]:
    """Logistic probe on MOFA+ factors; ``n_factors`` selected on validation."""
    fit, val, test = split
    n_classes = int(np.max(y)) + 1
    views, masked = [], []
    for j, block in enumerate(blocks):
        has = present[fit, j]
        centre = block[fit][has].mean(axis=0)
        x = block - centre
        scale = float(np.sqrt(np.mean(x[fit][has] ** 2))) or 1.0
        x = x / scale
        views.append(x)
        m = x[fit].copy()
        m[~has] = np.nan
        masked.append(m)
    best: Dict[str, Any] = {"val_f1": -1.0}
    for k in MOFA_FACTOR_GRID:
        w, tau = _fit_mofa(masked, min(k, len(fit) - 1), seed)
        z = project_factors(views, present, w, tau)
        clf = _logit(seed, y[fit]).fit(z[fit], y[fit])
        val_f1 = _f1(y[val], clf.predict(z[val]))
        if val_f1 > best["val_f1"] + 1e-12:
            proba = simple_mod._align_proba(
                clf.predict_proba(z[test]), clf.classes_, n_classes
            )
            best = {"val_f1": val_f1, "proba": proba, "pred": proba.argmax(axis=1),
                    "setting": f"n_factors={k}"}
    return best


# ---- Evaluation -------------------------------------------------------------
def _rows(arm, fold, seed, init_seed, y_te, res, n_fit) -> List[Dict[str, Any]]:
    metrics = simple_mod._metrics(y_te, res["proba"])
    # DIABLO's class call is the weighted vote; AUC keeps the averaged scores.
    metrics["accuracy"] = float(np.mean(res["pred"] == y_te))
    metrics["macro_f1"] = _f1(y_te, res["pred"])
    if arm == "diablo":  # averaged scores are not calibrated probabilities
        for name in ("log_loss", "brier", "balanced_accuracy"):
            metrics.pop(name, None)
    metrics["val_macro_f1_selected"] = res["val_f1"]
    metrics["n_fit"] = float(n_fit)
    return [
        {"arm": arm, "fold": fold, "seed": int(seed), "model_seed": init_seed,
         "partition_seed": int(seed), "metric": m, "value": v, "n": len(y_te)}
        for m, v in metrics.items()
    ]


def fold_rows(
    method: str, blocks: Sequence[np.ndarray], present: np.ndarray, y: np.ndarray,
    split: Split, layers: Sequence[str], *, fold: int, seed: int, model_seed: int,
) -> Tuple[List[Dict[str, Any]], str]:
    """Rows and selected setting of one method (``diablo`` or ``mofa``) on one fold."""
    fit, _, test = split
    if method == "diablo":
        res = diablo_fold(blocks, y, split, layers, seed=model_seed)
    elif method == "mofa":
        res = mofa_fold(blocks, present, y, split, seed=model_seed)
    else:
        raise ValueError(f"Unknown method: {method}")
    return _rows(method, fold, seed, model_seed, y[test], res, len(fit)), res["setting"]


# Wider logistic C grid of the penalty-grid sensitivity.
SENS_LOGIT_CS = (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0)


def simple_rows(
    data: Mapping[str, Any], layers: Sequence[str], *, n_folds: int, seed: int,
    model_seed: int, max_features_per_omic: int, val_ratio: float = 0.25,
    logit_cs: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    return simple_mod.evaluate_simple_baselines(
        data, layers, n_folds=n_folds, seed=int(seed), model_seed=int(model_seed),
        max_features_per_omic=max_features_per_omic, val_ratio=val_ratio,
        logit_cs=logit_cs if logit_cs is not None else LOGIT_CS,
    )
