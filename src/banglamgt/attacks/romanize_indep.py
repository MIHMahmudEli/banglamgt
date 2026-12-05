"""Independent romanizer used only for training-time augmentation (never for attacks).

Built on a different scheme from the benchmark's transliteration attack, so that a detector
trained with these copies has not seen the attack's spelling conventions:

* base: OPTITRANS (``indic_transliteration``), a Harvard-Kyoto-style scheme;
* informal post-processing: lower case, no diacritics, ``v`` -> ``b``, sentence marks ->
  full stop, Bengali digits -> ASCII, word-final inherent vowel dropped;
* the inherent vowel is written ``a`` (``natun``, ``karechhe``), whereas the benchmark
  attack writes ``o`` (``notun``, ``korechhe``) and adds a probabilistic noise model
  (vowel dropping, ``ph->f`` ...); this romanizer is deterministic and has no noise model.
"""

from __future__ import annotations

import re

_BN_CONS = "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহৎড়ঢ়য়"
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_PRE = [("ড়", "র"), ("ঢ়", "র"), ("য়", "য"), ("ৎ", "ত্")]
_POST = [
    ("RRi", "ri"), ("RRI", "ri"), ("Ri", "ri"), ("RI", "ri"), ("R", "ri"),
    (".N", "n"), ("~N", "n"), ("~n", "n"), ("N^", "n"), ("JN", "n"), ("~", ""),
    ("Sh", "sh"), ("sh", "sh"), ("S", "sh"),
    ("Th", "th"), ("Dh", "dh"), ("T", "t"), ("D", "d"), ("N", "n"),
    ("M", "ng"), ("H", "h"),
    ("A", "a"), ("I", "i"), ("U", "u"), ("E", "e"), ("O", "o"),
    ("v", "b"), ("x", "kkh"), ("|", "."), ("।", "."), ("॥", "."),
]


def _word(token: str) -> str:
    from indic_transliteration import sanscript

    m = re.match(r"^(.*?)([^ঀ-৿]*)$", token, flags=re.S)  # split trailing marks
    w, tail = m.group(1), m.group(2)
    for a, b in _PRE:
        w = w.replace(a, b)
    out = sanscript.transliterate(w, sanscript.BENGALI, sanscript.OPTITRANS)
    out = out.replace("়", "")
    for a, b in _POST:
        out = out.replace(a, b)
    letters = [c for c in w if "ঀ" <= c <= "৿"]
    if len(letters) >= 2 and letters[-1] in _BN_CONS and out.endswith("a"):
        out = out[:-1]  # word-final inherent vowel is not pronounced / not typed
    out = re.sub("[ঀ-৿]", "", out)  # drop any sign without a Latin mapping
    for a, b in _POST:
        tail = tail.replace(a, b)
    return out.lower() + tail


def romanize_independent(text: str) -> str:
    text = text.translate(_BN_DIGITS)
    parts = re.split(r"(\s+)", text)
    return "".join(_word(p) if re.search("[ঀ-৿]", p) else p for p in parts)
