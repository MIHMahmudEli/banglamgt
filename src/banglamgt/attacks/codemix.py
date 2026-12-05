"""Code-mixing injection attack.

LLM variant (primary): rewrite swapping 15-30% of content words to English at natural
switch points, keeping Bangla grammar/function words (Matrix Language Frame style —
how Banglish is actually mixed). Uses the free-tier llama8b client.
A dictionary-based variant may be added later as `codemix_lex`.
"""

from __future__ import annotations

import numpy as np

from banglamgt.attacks.base import Attack, AttackResult
from banglamgt.generation.api_clients import ClaudeCLIGenerator
from banglamgt.generation.base import GenConfig, Generator
from banglamgt.utils.registry import ATTACKS
from banglamgt.utils.scriptcheck import lang_profile
from banglamgt.utils.textnorm import n_words

_PROMPT = (
    "Rewrite the following Bangla text as natural Bangla-English code-mixed text, the way "
    "educated Dhaka speakers write on Facebook: keep the Bangla grammar and sentence "
    "structure in Bangla script, but replace roughly {pct}% of the content words (nouns, "
    "adjectives, verbs) with their common English equivalents in Latin script at natural "
    "switch points. Do not translate the whole text. Do not add or remove information. "
    "Output only the rewritten text.\n\nText:\n{text}"
)


@ATTACKS.register("codemix")
class CodeMixAttack(Attack):
    name = "codemix"

    def __init__(self, mix_ratio: float = 0.3, generator: Generator | None = None):
        self.mix_ratio = mix_ratio
        # Claude default: llama8b ignores the mixing instruction in Bangla (tested
        # 2026-07-07: 0% latin share) — the sanity gate rejects its output
        self.generator = generator or ClaudeCLIGenerator()

    def attack(self, text: str, rng: np.random.Generator) -> AttackResult:
        prompt = _PROMPT.format(pct=int(self.mix_ratio * 100), text=text)
        r = self.generator.generate(prompt, GenConfig(temperature=0.7))
        if not r.ok:
            return AttackResult("", ok=False, meta={"error": r.error})
        out = r.text.strip()
        profile = lang_profile(out)
        len_ratio = n_words(out) / max(n_words(text), 1)
        # sanity: still majority Bangla, meaningful Latin share, length preserved
        ok = (
            profile["bangla"] >= 0.4 and 0.05 <= profile["latin"] <= 0.6 and 0.6 <= len_ratio <= 1.5
        )
        return AttackResult(
            out,
            ok=ok,
            meta={
                "mix_ratio_target": self.mix_ratio,
                "latin_share": profile["latin"],
                "len_ratio": round(len_ratio, 3),
            },
        )
