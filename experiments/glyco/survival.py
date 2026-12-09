"""Small, dependency-free survival tools for the Chapter 8 experiments.

* :func:`harrell_c` — Harrell's concordance index (ties in risk count 1/2).
* :class:`RidgeCox` — L2-penalised Cox model (Breslow ties), Newton–Raphson with
  step halving. When ``p > n`` it is fitted in the row space of ``X`` (exact for
  ridge, since the solution lies there).
* :func:`select_lambda_cvpl` — penalty chosen by cross-validated partial
  likelihood (Verweij & van Houwelingen 1993) on the training data only.
* :func:`cox_score_test` — per-feature score test of ``beta_j = 0`` with a fixed
  offset, vectorised over features.

Features are expected to be standardised by the caller.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm


def harrell_c(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    time, event, risk = (np.asarray(a, dtype=float) for a in (time, event, risk))
    ev = event.astype(bool)
    # comparable pairs: i had the event and t_i < t_j
    ti, tj = time[:, None], time[None, :]
    comp = ev[:, None] & (ti < tj)
    if not comp.any():
        return float("nan")
    ri, rj = risk[:, None], risk[None, :]
    conc = (ri > rj) & comp
    tied = (ri == rj) & comp
    return float((conc.sum() + 0.5 * tied.sum()) / comp.sum())


def _risk_set_index(time: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Order (descending time) and, per sorted position, the last position whose
    time is >= its own (so cumsums give Breslow risk-set sums with ties)."""
    order = np.argsort(-time, kind="stable")
    t_sorted = time[order]
    # positions with equal time share the cumsum at the end of their tie block
    _, first_idx, counts = np.unique(-t_sorted, return_index=True, return_counts=True)
    end = np.empty(len(t_sorted), dtype=int)
    for f, c in zip(first_idx, counts):
        end[f:f + c] = f + c - 1
    return order, end


def cox_loglik(beta: np.ndarray, x: np.ndarray, time: np.ndarray, event: np.ndarray,
               offset: Optional[np.ndarray] = None) -> float:
    order, end = _risk_set_index(time)
    xs, ds = x[order], event[order].astype(bool)
    eta = xs @ beta + (0.0 if offset is None else offset[order])
    m = eta.max()
    w = np.exp(eta - m)
    s0 = np.cumsum(w)[end]
    return float((eta[ds] - (np.log(s0[ds]) + m)).sum())


def _grad_hess(beta, xs, ds, end, off):
    eta = xs @ beta + off
    w = np.exp(eta - eta.max())
    s0 = np.cumsum(w)[end]
    s1 = np.cumsum(w[:, None] * xs, axis=0)[end]
    s2 = np.cumsum(w[:, None, None] * (xs[:, :, None] * xs[:, None, :]), axis=0)[end]
    mu = s1[ds] / s0[ds, None]
    grad = (xs[ds] - mu).sum(axis=0)
    hess = (s2[ds] / s0[ds, None, None]).sum(axis=0) - mu.T @ mu
    return grad, hess


class RidgeCox:
    """Objective: ``-loglik / n + lam / 2 * ||beta||^2``."""

    def __init__(self, lam: float = 1.0, max_iter: int = 50, tol: float = 1e-8):
        self.lam = float(lam)
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, time: np.ndarray, event: np.ndarray,
            offset: Optional[np.ndarray] = None) -> "RidgeCox":
        x = np.asarray(x, dtype=float)
        n, p = x.shape
        vt = None
        if p > n:
            u, s, vt = np.linalg.svd(x, full_matrices=False)
            xr = u * s
        else:
            xr = x
        order, end = _risk_set_index(np.asarray(time, float))
        xs, ds = xr[order], np.asarray(event)[order].astype(bool)
        off = np.zeros(n) if offset is None else np.asarray(offset, float)[order]

        def objective(b):
            eta = xs @ b + off
            m = eta.max()
            s0 = np.cumsum(np.exp(eta - m))[end]
            ll = (eta[ds] - (np.log(s0[ds]) + m)).sum()
            return -ll / n + 0.5 * self.lam * b @ b

        beta = np.zeros(xr.shape[1])
        f_old = objective(beta)
        for _ in range(self.max_iter):
            g, h = _grad_hess(beta, xs, ds, end, off)
            g_obj = -g / n + self.lam * beta
            h_obj = h / n + self.lam * np.eye(len(beta))
            step = np.linalg.solve(h_obj, g_obj)
            if not np.all(np.isfinite(step)):
                break
            t = 1.0
            accepted = False
            while t >= 1e-6:
                cand = beta - t * step
                with np.errstate(over="ignore", invalid="ignore"):
                    f_new = objective(cand)
                if np.isfinite(f_new) and f_new <= f_old + 1e-12:
                    accepted = True
                    break
                t *= 0.5
            if not accepted:
                break  # no finite improving step: keep the current iterate
            beta = cand
            if abs(f_old - f_new) < self.tol * max(1.0, abs(f_old)):
                f_old = f_new
                break
            f_old = f_new
        self.coef_ = beta if vt is None else vt.T @ beta
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, float) @ self.coef_


def select_lambda_cvpl(x: np.ndarray, time: np.ndarray, event: np.ndarray,
                       lambdas: Sequence[float], n_folds: int = 3,
                       seed: int = 0) -> float:
    """Pick ``lam`` maximising the cross-validated partial likelihood."""
    from sklearn.model_selection import StratifiedKFold

    event = np.asarray(event).astype(int)
    n_ev = int(event.sum())
    if n_ev < 2 * n_folds or (len(event) - n_ev) < n_folds:
        return float(np.median(lambdas))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = np.zeros(len(lambdas))
    for tr, _ in skf.split(x, event):
        for k, lam in enumerate(lambdas):
            b = RidgeCox(lam).fit(x[tr], time[tr], event[tr]).coef_
            scores[k] += (cox_loglik(b, x, time, event)
                          - cox_loglik(b, x[tr], time[tr], event[tr]))
    return float(lambdas[int(np.argmax(scores))])


def cox_score_test(x: np.ndarray, time: np.ndarray, event: np.ndarray,
                   offset: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Score test for each column of ``x`` (one-covariate Cox with offset).

    Returns ``(z, p)``: signed score statistic and two-sided p-value.
    """
    x = np.asarray(x, float)
    order, end = _risk_set_index(np.asarray(time, float))
    xs, ds = x[order], np.asarray(event)[order].astype(bool)
    eta = np.zeros(len(xs)) if offset is None else np.asarray(offset, float)[order]
    w = np.exp(eta - eta.max())
    s0 = np.cumsum(w)[end]
    s1 = np.cumsum(w[:, None] * xs, axis=0)[end]
    s2 = np.cumsum(w[:, None] * xs ** 2, axis=0)[end]
    mu = s1[ds] / s0[ds, None]
    u = (xs[ds] - mu).sum(axis=0)
    info = (s2[ds] / s0[ds, None] - mu ** 2).sum(axis=0)
    z = np.where(info > 1e-12, u / np.sqrt(np.clip(info, 1e-12, None)), 0.0)
    return z, 2 * norm.sf(np.abs(z))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def nadeau_bengio_ci(diffs: np.ndarray, n_train: int, n_test: int,
                     level: float = 0.95) -> Tuple[float, float, float]:
    """Corrected resampled t interval for the mean of repeated-CV differences.

    ``diffs`` holds one paired difference per (repeat, fold).
    """
    from scipy.stats import t as tdist

    d = np.asarray(diffs, float)
    d = d[np.isfinite(d)]
    k = len(d)
    if k < 2:
        return float(np.mean(d)) if k else float("nan"), float("nan"), float("nan")
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    se = np.sqrt((1.0 / k + n_test / n_train) * var)
    half = float(tdist.ppf(0.5 + level / 2, df=k - 1) * se)
    return mean, mean - half, mean + half
