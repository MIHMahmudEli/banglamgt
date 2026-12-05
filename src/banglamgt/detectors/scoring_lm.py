"""Scoring LM wrapper: one forward pass -> TokenStats for a text. Runs on
Kaggle GPU; loads a causal LM in 4-bit NF4. Also exposes tokenizer-fragmentation stats
(fertility) used for RQ3 and the proposed method (features/tokenizer_frag).

The forward-pass math is isolated in `stats_from_logits` so it is unit-testable with a
tiny random-logits fixture — no model download needed for tests.
"""

from __future__ import annotations

import numpy as np

from banglamgt.detectors.base import TokenStats


def stats_from_logits(logits: np.ndarray, target_ids: np.ndarray) -> TokenStats:
    """logits: [T, V] for positions predicting target_ids[0..T-1] (already shifted).
    Returns per-target TokenStats. Pure numpy so it is testable without torch."""
    # stable log-softmax
    m = logits.max(axis=-1, keepdims=True)
    logZ = m[:, 0] + np.log(np.exp(logits - m).sum(axis=-1))
    logprobs = logits - logZ[:, None]  # [T, V]
    probs = np.exp(logprobs)

    idx = np.arange(len(target_ids))
    lp = logprobs[idx, target_ids]
    # rank = #tokens strictly more probable than the actual one (0 = model's top pick)
    rank = (logits > logits[idx, target_ids][:, None]).sum(axis=-1).astype(np.float64)
    mu = (probs * logprobs).sum(axis=-1)
    var = (probs * logprobs**2).sum(axis=-1) - mu**2
    return TokenStats(logprob=lp, rank=rank, mu=mu, var=np.clip(var, 0.0, None))


class ScoringLM:
    """Lazy 4-bit causal-LM scorer. GPU-only; import-safe without torch installed."""

    def __init__(self, model_id: str, device: str = "cuda"):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._tok = None

    def _ensure(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, quantization_config=bnb, device_map={"": 0}
        ).eval()

    def token_stats(self, text: str, max_length: int = 1024) -> TokenStats:
        import torch

        self._ensure()
        ids = self._tok(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = ids["input_ids"].to(self.device)
        if input_ids.shape[1] < 2:
            empty = np.array([], dtype=np.float64)
            return TokenStats(empty, empty, empty, empty)
        with torch.no_grad():
            logits = self._model(input_ids).logits[0]  # [T, V]
        logits = logits[:-1].float().cpu().numpy()  # predict tokens 1..T-1
        targets = input_ids[0, 1:].cpu().numpy()
        return stats_from_logits(logits, targets)

    def fertility(self, text: str) -> dict:
        """Tokenizer fragmentation for RQ3: tokens per word / per char."""
        self._ensure()
        n_tok = len(self._tok(text, add_special_tokens=False)["input_ids"])
        n_words = max(len(text.split()), 1)
        return {
            "tokens_per_word": n_tok / n_words,
            "tokens_per_char": n_tok / max(len(text), 1),
            "n_tokens": n_tok,
        }
