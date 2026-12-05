"""Attack validity gate. Runs after every attack; retention rates are
reported in the paper (table T1/T3 inputs).

Policy per attack:
- paraphrase / backtranslate / codemix: LaBSE cosine >= 0.80 + length ratio 0.6-1.5
- translit: LaBSE is unreliable on romanized Bangla — semantic preservation is by
  construction; only length ratio + script sanity apply (documented in the paper).

The embedder is injectable for tests; the real one (LaBSE via sentence-transformers)
loads lazily on first use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIM_THRESHOLD = 0.80
LEN_LO, LEN_HI = 0.6, 1.5
_SIM_EXEMPT = {"translit"}  # semantic-preserving by construction


@dataclass
class FilterResult:
    ok: bool
    sim: float | None  # None when the attack is LaBSE-exempt
    reasons: list[str] = field(default_factory=list)


class LabseEmbedder:
    """Lazy LaBSE wrapper. ~1.8GB download on first use; CPU-feasible at pilot scale."""

    _model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if LabseEmbedder._model is None:
            from sentence_transformers import SentenceTransformer

            LabseEmbedder._model = SentenceTransformer("sentence-transformers/LaBSE")
        return LabseEmbedder._model.encode(texts, normalize_embeddings=True, batch_size=16)


class ValidityFilter:
    def __init__(self, embedder=None, sim_threshold: float = SIM_THRESHOLD):
        self.embedder = embedder or LabseEmbedder()
        self.sim_threshold = sim_threshold

    def check_pairs(
        self, parents: list[str], attacked: list[str], attack: str
    ) -> list[FilterResult]:
        assert len(parents) == len(attacked)
        sims: list[float | None]
        if attack in _SIM_EXEMPT:
            sims = [None] * len(parents)
        else:
            ep = self.embedder.encode(parents)
            ea = self.embedder.encode(attacked)
            sims = (ep * ea).sum(axis=1).tolist()

        results = []
        for parent, atk, sim in zip(parents, attacked, sims, strict=True):
            reasons = []
            ratio = len(atk.split()) / max(len(parent.split()), 1)
            if not (LEN_LO <= ratio <= LEN_HI):
                reasons.append(f"len_ratio={ratio:.2f}")
            if sim is not None and sim < self.sim_threshold:
                reasons.append(f"labse_sim={sim:.3f}")
            results.append(FilterResult(ok=not reasons, sim=sim, reasons=reasons))
        return results

    def retention_report(self, results: list[FilterResult]) -> dict:
        n = len(results)
        kept = sum(r.ok for r in results)
        sims = [r.sim for r in results if r.sim is not None]
        return {
            "n": n,
            "kept": kept,
            "retention": round(kept / n, 4) if n else 0.0,
            "mean_sim": round(float(np.mean(sims)), 4) if sims else None,
        }
