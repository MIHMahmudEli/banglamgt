"""Detection metrics. Convention: higher score = more AI; label 1 = AI.

Thresholds for TPR@FPR are calibrated on the negative (human) score distribution of the
provided data; callers pass a clean-split calibration when evaluating attacked data so
the defender never sees the attack.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels, scores = _clean(labels, scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def threshold_at_fpr(neg_scores: np.ndarray, fpr: float) -> float:
    """Score threshold giving the target FPR on the human (negative) distribution."""
    neg_scores = neg_scores[~np.isnan(neg_scores)]
    return float(np.quantile(neg_scores, 1.0 - fpr))


def tpr_at_fpr(
    labels: np.ndarray,
    scores: np.ndarray,
    fpr: float = 0.01,
    threshold: float | None = None,
) -> float:
    """TPR at a fixed FPR. If threshold is None it is calibrated on these data's
    negatives; pass an external (clean-calibrated) threshold for attacked splits."""
    labels, scores = _clean(labels, scores)
    if threshold is None:
        neg = scores[labels == 0]
        if len(neg) == 0:
            return float("nan")
        threshold = threshold_at_fpr(neg, fpr)
    pos = scores[labels == 1]
    if len(pos) == 0:
        return float("nan")
    return float((pos > threshold).mean())


def bootstrap_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    fn=auroc,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20260707,
) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap CI for a metric fn(labels, scores)."""
    labels, scores = _clean(labels, scores)
    rng = np.random.default_rng(seed)
    point = fn(labels, scores)
    n = len(labels)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(labels[idx], scores[idx])
        if not np.isnan(v):
            stats.append(v)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2]) if stats else (np.nan, np.nan)
    return point, float(lo), float(hi)


def attack_success_rate(tpr_clean: float, tpr_attacked: float) -> float:
    """Relative TPR drop under attack at the clean-calibrated threshold."""
    if tpr_clean <= 0:
        return float("nan")
    return float((tpr_clean - tpr_attacked) / tpr_clean)


def _clean(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    mask = ~np.isnan(scores)
    return labels[mask], scores[mask]
