"""Zero-shot detector score functions, all pure functions of TokenStats so
they are testable without a GPU. Convention: HIGHER = more likely AI-generated.

Rationale for signs: AI text tends to be higher-likelihood (lower perplexity) and
higher-rank (more top-1 tokens) under an LM than human text, so we negate perplexity
and log-rank. Fast-DetectGPT's conditional-probability curvature is already oriented
so that machine text scores higher.
"""

from __future__ import annotations

import numpy as np

from banglamgt.detectors.base import TokenStats

_EPS = 1e-8


def log_perplexity_score(ts: TokenStats) -> float:
    # -log_ppl = mean token logprob; higher (less perplexed) -> more AI
    return float(np.mean(ts.logprob))


def log_rank_score(ts: TokenStats) -> float:
    # lower mean rank -> more AI; negate so higher = more AI (rank is 0-indexed)
    return float(-np.mean(np.log(ts.rank + 1.0)))


def fast_detectgpt_score(ts: TokenStats) -> float:
    """Analytic Fast-DetectGPT (Bao et al., ICLR 2024): conditional-probability
    curvature = (sum logp(actual) - sum mu) / sqrt(sum var). No perturbation model."""
    num = float(np.sum(ts.logprob) - np.sum(ts.mu))
    den = float(np.sqrt(np.sum(ts.var) + _EPS))
    return num / den


ZEROSHOT_SCORERS = {
    "logppl": log_perplexity_score,
    "logrank": log_rank_score,
    "fastdetectgpt": fast_detectgpt_score,
}


def all_scores(ts: TokenStats) -> dict[str, float]:
    if ts.n_tokens == 0:
        return {k: float("nan") for k in ZEROSHOT_SCORERS}
    return {name: fn(ts) for name, fn in ZEROSHOT_SCORERS.items()}
