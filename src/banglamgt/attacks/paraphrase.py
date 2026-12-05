"""Paraphrase attack — LLM rewrite in-language, chunked at sentence
boundaries so long documents don't drift. Reimplemented from spec (pird repo not
available). Default rewriter: Mistral (free-tier quota covers the whole attack set)."""

from __future__ import annotations

import numpy as np

from banglamgt.attacks.base import Attack, AttackResult
from banglamgt.generation.api_clients import MistralGenerator
from banglamgt.generation.base import GenConfig, Generator
from banglamgt.utils.registry import ATTACKS
from banglamgt.utils.scriptcheck import lang_profile
from banglamgt.utils.textnorm import n_words, sentences

_PROMPT = (
    "Rewrite the following Bangla text in your own words, in Bangla (বাংলা). Preserve "
    "every fact and the approximate length, but change the wording and sentence "
    "structure. Output only the rewritten Bangla text, no preamble.\n\nText:\n{chunk}"
)
CHUNK_WORDS = 120  # rewrite in sentence-grouped chunks to limit content drift


def _chunks(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    out, cur, cur_n = [], [], 0
    for s in sentences(text):
        cur.append(s)
        cur_n += n_words(s)
        if cur_n >= max_words:
            out.append(" ".join(cur))
            cur, cur_n = [], 0
    if cur:
        out.append(" ".join(cur))
    return out


@ATTACKS.register("paraphrase")
class ParaphraseAttack(Attack):
    name = "paraphrase"

    def __init__(self, generator: Generator | None = None, temperature: float = 0.7):
        self.generator = generator or MistralGenerator()
        self.temperature = temperature

    def attack(self, text: str, rng: np.random.Generator) -> AttackResult:
        cfg = GenConfig(temperature=self.temperature, max_tokens=3500)
        rewritten: list[str] = []
        for chunk in _chunks(text):
            r = self.generator.generate(_PROMPT.format(chunk=chunk), cfg)
            if not r.ok:
                return AttackResult("", ok=False, meta={"error": r.error})
            rewritten.append(r.text.strip())
        out = " ".join(rewritten)
        profile = lang_profile(out)
        len_ratio = n_words(out) / max(n_words(text), 1)
        ok = profile["bangla"] >= 0.85 and 0.6 <= len_ratio <= 1.5
        return AttackResult(
            out,
            ok=ok,
            meta={
                "n_chunks": len(rewritten),
                "len_ratio": round(len_ratio, 3),
                "bangla_share": profile["bangla"],
                "temperature": self.temperature,
            },
        )
