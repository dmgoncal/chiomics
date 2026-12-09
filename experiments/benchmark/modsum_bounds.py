"""Analytical controls for the modular-sum synergy task.

Idealised setting: A, B independent and uniform on {0..K-1}, observed exactly,
Y = (A + B) mod K. An *additive* classifier scores class k as u_k(A) + v_k(B)
(this is what additive fusion + a linear readout can express, whatever the
per-modality encoders compute).

Reports, for K = 3:
- the best accuracy and best macro-F1 over every deterministic decision rule
  h: {0..K-1}^2 -> {0..K-1} that additive scores can realise with strict margins
  (LP feasibility check per rule, exhaustive over K**(K*K) rules);
- the population cross-entropy of the CE-optimal additive model.

Expected output: max accuracy 7/9, max macro-F1 7/9, CE optimum log 3 (uniform).
These bounds are for the noiseless deterministic construction only; they do not
automatically extend to noisy observations or stochastic label mixtures.

  python -m experiments.benchmark.modsum_bounds
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from scipy.optimize import linprog

K = 3
CELLS = [(a, b) for a in range(K) for b in range(K)]
Y = [(a + b) % K for a, b in CELLS]


def _macro_f1(h) -> float:
    total = 0.0
    for k in range(K):
        tp = sum(1 for i in range(len(CELLS)) if h[i] == k and Y[i] == k)
        fp = sum(1 for i in range(len(CELLS)) if h[i] == k and Y[i] != k)
        fn = sum(1 for i in range(len(CELLS)) if h[i] != k and Y[i] == k)
        total += 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return total / K


def _accuracy(h) -> float:
    return sum(h[i] == Y[i] for i in range(len(CELLS))) / len(CELLS)


def _additively_realisable(h) -> bool:
    """Exist u, v with u_p(a)+v_p(b) >= u_k(a)+v_k(b)+1, p = h(a,b), all k != p?"""
    nvar = 2 * K * K  # u[k, a] then v[k, b]
    rows, rhs = [], []
    for i, (a, b) in enumerate(CELLS):
        p = h[i]
        for k in range(K):
            if k == p:
                continue
            r = np.zeros(nvar)
            r[k * K + a] += 1
            r[K * K + k * K + b] += 1
            r[p * K + a] -= 1
            r[K * K + p * K + b] -= 1
            rows.append(r)
            rhs.append(-1.0)
    res = linprog(
        np.zeros(nvar), A_ub=np.array(rows), b_ub=np.array(rhs),
        bounds=[(-50, 50)] * nvar, method="highs",
    )
    return res.status == 0


def best_additive_rule(score) -> tuple[float, tuple]:
    rules = sorted(itertools.product(range(K), repeat=K * K), key=lambda h: -score(h))
    for h in rules:
        if _additively_realisable(h):
            return score(h), h
    raise RuntimeError("no realisable rule")


def ce_optimal_additive(restarts: int = 20) -> float:
    a = torch.tensor([c[0] for c in CELLS])
    b = torch.tensor([c[1] for c in CELLS])
    y = torch.tensor(Y)
    best = math.inf
    torch.manual_seed(0)
    for _ in range(restarts):
        u = torch.randn(K, K, requires_grad=True)
        v = torch.randn(K, K, requires_grad=True)
        opt = torch.optim.LBFGS([u, v], max_iter=2000)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(u[a] + v[b], y)
            loss.backward()
            return loss

        for _ in range(5):
            opt.step(closure)
        with torch.no_grad():
            best = min(best, torch.nn.functional.cross_entropy(u[a] + v[b], y).item())
    return best


def main() -> None:
    acc, h_acc = best_additive_rule(_accuracy)
    f1, h_f1 = best_additive_rule(_macro_f1)
    ce = ce_optimal_additive()
    print(f"K = {K}, Y = (A + B) mod K, A, B uniform and observed exactly")
    print(f"max additive accuracy  = {acc:.4f} (rule {h_acc})")
    print(f"max additive macro-F1  = {f1:.4f} (rule {h_f1})")
    print(f"CE-optimal additive CE = {ce:.4f}; log K = {math.log(K):.4f}")


if __name__ == "__main__":
    main()
