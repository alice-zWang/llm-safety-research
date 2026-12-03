"""Logistic regression fitted from scratch with numpy (no external stats package).

Model:  P(success) = sigmoid(z),  z = X @ beta,  sigmoid(z) = 1 / (1 + exp(-z))

Fitting uses IRLS (iteratively reweighted least squares), which is Newton's method
for this model:
    p = sigmoid(X beta),  W = diag(p (1 - p)),  gradient g = X^T (y - p),
    Hessian-like matrix H = X^T W X,  update  beta <- beta + H^{-1} g.

Two kinds of standard error are returned:
* "naive": sqrt(diag(H^{-1})), which assumes every row is independent.
* "cluster": the sandwich estimator grouped by behavior,
      V = H^{-1} (sum_g s_g s_g^T) H^{-1},  s_g = X_g^T (y_g - p_g),
  which allows responses to the same behavior to be correlated. Use this one.

Categorical factors become 0/1 "dummy" columns, with one baseline level per factor
left out (its effect is absorbed into the intercept).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def design_matrix(rows: Sequence[dict], factors: Sequence[str], baselines: dict[str, str],
                  interactions: Sequence[tuple[str, str]] = ()) -> tuple[np.ndarray, list[str]]:
    """Build X with an intercept, dummies for each factor, and products for interactions.

    Raises ValueError if any column is constant or X is not full rank. For example, a
    factor with a single level (like "format" in this study) duplicates the intercept,
    so its coefficient could not be estimated.
    """
    cols, names = [np.ones(len(rows))], ["intercept"]
    dummies: dict[str, list[tuple[str, np.ndarray]]] = {}
    for f in factors:
        levels = sorted({str(r[f]) for r in rows})
        if len(levels) < 2:
            raise ValueError(f"factor '{f}' has only one level ({levels}); it cannot be estimated - drop it")
        if baselines[f] not in levels:
            raise ValueError(f"baseline '{baselines[f]}' not found among levels of '{f}': {levels}")
        dummies[f] = []
        for lv in levels:
            if lv == baselines[f]:
                continue
            col = np.array([1.0 if str(r[f]) == lv else 0.0 for r in rows])
            dummies[f].append((lv, col))
            cols.append(col)
            names.append(f"{f}={lv}")
    for f1, f2 in interactions:
        for lv1, c1 in dummies[f1]:
            for lv2, c2 in dummies[f2]:
                prod = c1 * c2
                if prod.any():
                    cols.append(prod)
                    names.append(f"{f1}={lv1} x {f2}={lv2}")
    X = np.column_stack(cols)
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        raise ValueError(f"design matrix has rank {rank} < {X.shape[1]} columns: some columns are linear "
                         "combinations of others (e.g. a cell with no data, or a redundant factor)")
    return X, names


def fit_logistic(X: np.ndarray, y: np.ndarray, clusters: Sequence | None = None,
                 max_iter: int = 100, tol: float = 1e-10) -> dict:
    """Fit by IRLS. Returns coefficients, naive and cluster-robust SEs, and odds ratios."""
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    converged = False
    for it in range(max_iter):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        w = p * (1 - p)
        H = X.T @ (X * w[:, None])
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    z = np.clip(X @ beta, -30, 30)
    p = 1 / (1 + np.exp(-z))
    H = X.T @ (X * (p * (1 - p))[:, None])
    H_inv = np.linalg.inv(H)
    out = {"beta": beta, "se_naive": np.sqrt(np.diag(H_inv)), "odds_ratio": np.exp(beta),
           "converged": converged, "iterations": it + 1,
           # Huge coefficients usually mean "separation": some cell has all 0s or all 1s.
           "separation_warning": bool(np.max(np.abs(beta)) > 10)}
    if clusters is not None:
        clusters = np.asarray(clusters)
        meat = np.zeros_like(H)
        for c in np.unique(clusters):
            m = clusters == c
            s = X[m].T @ (y[m] - p[m])
            meat += np.outer(s, s)
        out["se_cluster"] = np.sqrt(np.diag(H_inv @ meat @ H_inv))
    return out


def summary_table(names: list[str], fit: dict) -> str:
    se = fit.get("se_cluster", fit["se_naive"])
    kind = "cluster-robust" if "se_cluster" in fit else "naive"
    lines = [f"| Term | Coefficient | SE ({kind}) | Odds ratio |", "|---|---|---|---|"]
    for n, b, s, o in zip(names, fit["beta"], se, fit["odds_ratio"]):
        lines.append(f"| {n} | {b:+.3f} | {s:.3f} | {o:.2f} |")
    if fit["separation_warning"]:
        lines.append("\nWarning: very large coefficients suggest separation (a cell with all 0s or all 1s).")
    return "\n".join(lines)
