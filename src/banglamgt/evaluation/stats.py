"""Statistical tests for detector comparison. Fast DeLong test for the
difference between two AUROCs computed on the SAME samples (DeLong et al. 1988; fast
algorithm of Sun & Xu 2014)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    tr = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        tr[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = tr
    return out


def _fast_delong(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Structural components V10 (per positive) and V01 (per negative) for one or more
    classifiers. pos: [k, m], neg: [k, n] scores. Returns (aucs, covariance)."""
    m, n = pos.shape[1], neg.shape[1]
    k = pos.shape[0]
    tx = np.array([_midrank(pos[r]) for r in range(k)])
    ty = np.array([_midrank(neg[r]) for r in range(k)])
    tz = np.array([_midrank(np.concatenate([pos[r], neg[r]])) for r in range(k)])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v10 = (tz[:, :m] - tx) / n
    v01 = 1.0 - (tz[:, m:] - ty) / m
    s10 = np.cov(v10)
    s01 = np.cov(v01)
    cov = s10 / m + s01 / n
    cov = np.atleast_2d(cov)
    return aucs, cov


def delong_test(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Two-sided DeLong test that AUROC(a) != AUROC(b) on the same labeled samples."""
    labels = np.asarray(labels)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    labels, a, b = labels[mask], a[mask], b[mask]
    pos = np.vstack([a[labels == 1], b[labels == 1]])
    neg = np.vstack([a[labels == 0], b[labels == 0]])
    aucs, cov = _fast_delong(pos, neg)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        z = 0.0 if aucs[0] == aucs[1] else np.inf * np.sign(aucs[0] - aucs[1])
    else:
        z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else 0.0
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta": float(aucs[0] - aucs[1]),
        "z": float(z),
        "p": float(p),
    }


def holm_bonferroni(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni step-down; returns rejection decisions aligned to input order."""
    order = np.argsort(pvals)
    m = len(pvals)
    reject = [False] * m
    for rank, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject
