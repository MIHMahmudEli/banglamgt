"""Detector interface + the shared per-token statistics that back the zero-shot
detectors. One LM forward pass yields TokenStats; perplexity, log-rank, and
Fast-DetectGPT are pure functions of it — so scoring runs once on GPU and every metric
is recomputed on CPU (the 'score once, evaluate many' contract)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TokenStats:
    """Per-token statistics for one text under one scoring LM (aligned to targets)."""

    logprob: np.ndarray  # log p(actual token | context)
    rank: np.ndarray  # rank of actual token in the next-token distribution (0 = top)
    mu: np.ndarray  # E_{v~p}[log p(v)] — expected logprob under the model's own dist
    var: np.ndarray  # Var_{v~p}[log p(v)]

    @property
    def n_tokens(self) -> int:
        return int(self.logprob.shape[0])


class Detector(ABC):
    name: str

    @abstractmethod
    def score(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        """Per-text scores; HIGHER = more likely AI-generated. Deterministic."""
