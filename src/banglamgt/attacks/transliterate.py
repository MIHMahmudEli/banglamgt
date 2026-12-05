"""Transliteration attack — Bangla script -> informal romanized Banglish.

Two layers:
1. Deterministic phonetic romanization (Avro-style, tuned to how Banglish is actually
   typed in Facebook comments, not scholarly ISO-15919).
2. A probabilistic noise model producing informal variants ("Murad Takla" style):
   ph->f, sh->s, interior-vowel dropping (amar->amr), oi->oy. Noise level `p` is the
   ablation knob.

Content is preserved by construction; validation is script-sanity (no Bengali chars
remain) + length ratio, enforced here, plus corpus-level checks in filter.py.
"""

from __future__ import annotations

import re

import numpy as np

from banglamgt.attacks.base import Attack, AttackResult
from banglamgt.utils.registry import ATTACKS
from banglamgt.utils.scriptcheck import lang_profile

# independent vowels
_VOWELS = {
    "অ": "o",
    "আ": "a",
    "ই": "i",
    "ঈ": "i",
    "উ": "u",
    "ঊ": "u",
    "ঋ": "ri",
    "এ": "e",
    "ঐ": "oi",
    "ও": "o",
    "ঔ": "ou",
}
# vowel signs (matras)
_MATRAS = {
    "া": "a",
    "ি": "i",
    "ী": "i",
    "ু": "u",
    "ূ": "u",
    "ৃ": "ri",
    "ে": "e",
    "ৈ": "oi",
    "ো": "o",
    "ৌ": "ou",
}
_CONSONANTS = {
    "ক": "k",
    "খ": "kh",
    "গ": "g",
    "ঘ": "gh",
    "ঙ": "ng",
    "চ": "ch",
    "ছ": "chh",
    "জ": "j",
    "ঝ": "jh",
    "ঞ": "n",
    "ট": "t",
    "ঠ": "th",
    "ড": "d",
    "ঢ": "dh",
    "ণ": "n",
    "ত": "t",
    "থ": "th",
    "দ": "d",
    "ধ": "dh",
    "ন": "n",
    "প": "p",
    "ফ": "ph",
    "ব": "b",
    "ভ": "bh",
    "ম": "m",
    "য": "j",
    "র": "r",
    "ল": "l",
    "শ": "sh",
    "ষ": "sh",
    "স": "s",
    "হ": "h",
    "ড়": "r",
    "ঢ়": "rh",
    "য়": "y",
    "ৎ": "t",
}
_MODIFIERS = {"ং": "ng", "ঃ": "h", "ঁ": "", "়": ""}  # 09BC = stray nukta
_HASANTA = "্"
# NFC keeps these DECOMPOSED (Bengali is composition-excluded in Unicode): fold
# consonant+nukta sequences to their precomposed forms before table lookup
_NUKTA_FOLD = {
    "য়": "য়",  # jo+nukta -> antahstha yo
    "ড়": "ড়",  # ddo+nukta -> rro
    "ঢ়": "ঢ়",  # ddho+nukta -> rrho
}
_DIGITS = {chr(0x09E6 + i): str(i) for i in range(10)}  # ০-৯ -> 0-9
_DARI = {"।": ".", "॥": "."}

# informal noise substitutions applied per-word with probability p
_NOISE_SUBS = [
    ("ph", "f"),
    ("sh", "s"),
    ("chh", "ch"),
    ("oi", "oy"),
    ("ee", "i"),
    ("bh", "v"),
]
_INTERIOR_O = re.compile(r"(?<=[bcdfghjklmnpqrstvwxyz])o(?=[bcdfghjklmnpqrstvwxyz])")


def romanize_word(word: str) -> str:
    """Deterministic romanization of one Bangla word; non-Bangla chars pass through."""
    for seq, precomposed in _NUKTA_FOLD.items():
        word = word.replace(seq, precomposed)
    out: list[str] = []
    chars = list(word)
    i = 0
    while i < len(chars):
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else None
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            if nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += 2
                continue
            if nxt == _HASANTA:  # conjunct: suppress inherent vowel
                i += 2
                continue
            # inherent vowel: kept word-internally, dropped word-finally
            # (আমার->amar but করব->korbo: final consonant before end gets none)
            is_last = i == len(chars) - 1 or all(
                c in _MODIFIERS or c in _DARI for c in chars[i + 1 :]
            )
            if not is_last:
                out.append("o")
            i += 1
            continue
        out.append(
            _VOWELS.get(ch)
            or _MATRAS.get(ch)  # stray matra
            or _MODIFIERS.get(ch, None)
            if ch in {**_VOWELS, **_MATRAS, **_MODIFIERS}
            else _DIGITS.get(ch, _DARI.get(ch, ch))
        )
        i += 1
    return "".join(out)


def add_noise(word: str, p: float, rng: np.random.Generator) -> str:
    """Informal Banglish noise: each rule fires independently w.p. p per word."""
    for src, dst in _NOISE_SUBS:
        if src in word and rng.random() < p:
            word = word.replace(src, dst)
    # vowel dropping: amar -> amr (only one interior 'o'/'a', keeps readability)
    if len(word) > 4 and rng.random() < p:
        word = _INTERIOR_O.sub("", word, count=1)
    return word


@ATTACKS.register("translit")
class TransliterationAttack(Attack):
    name = "translit"

    def __init__(self, noise_p: float = 0.3):
        self.noise_p = noise_p

    def attack(self, text: str, rng: np.random.Generator) -> AttackResult:
        words = [add_noise(romanize_word(w), self.noise_p, rng) for w in text.split()]
        out = " ".join(words)
        profile = lang_profile(out)
        len_ratio = len(out) / max(len(text), 1)
        ok = profile["bangla"] == 0.0 and 0.8 <= len_ratio <= 2.5
        return AttackResult(
            out,
            ok=ok,
            meta={
                "noise_p": self.noise_p,
                "len_ratio": round(len_ratio, 3),
                "residual_bangla": profile["bangla"],
            },
        )
