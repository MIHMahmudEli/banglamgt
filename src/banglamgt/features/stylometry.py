"""Script-independent stylometry + script-structure features for SARD.

These are computed identically on Bangla-script and romanized text, so they carry signal
across the transliteration boundary where token-level features do not. Feature definitions
depend only on words, characters, punctuation, and unicode script class -- never on a
tokenizer.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from banglamgt.utils.scriptcheck import _char_class
from banglamgt.utils.textnorm import sentences

_PUNCT = set(".,!?;:।॥-()[]\"'‘’“”")
_WORD_RE = re.compile(r"\S+")


def _distinct_n(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def _yules_k(tokens: list[str]) -> float:
    """Yule's K vocabulary-richness measure (scale-robust; higher = more repetitive)."""
    n = len(tokens)
    if n == 0:
        return 0.0
    freqs = Counter(tokens)
    m1 = n
    m2 = sum(f * f for f in freqs.values())
    return 10000.0 * (m2 - m1) / (m1 * m1) if m1 else 0.0


def stylometry_features(text: str) -> dict[str, float]:
    """F2 (structural stylometry) + F4 (script structure). ~20 features."""
    words = _WORD_RE.findall(text)
    nw = len(words)
    chars = [c for c in text if not c.isspace()]
    nc = max(len(chars), 1)
    sents = sentences(text)

    # F2: structural stylometry (script-independent)
    sent_lens = [len(_WORD_RE.findall(s)) for s in sents] or [0]
    mean_sl = sum(sent_lens) / len(sent_lens)
    var_sl = sum((x - mean_sl) ** 2 for x in sent_lens) / len(sent_lens)
    burstiness = (var_sl**0.5) / mean_sl if mean_sl > 0 else 0.0
    word_lens = [len(w) for w in words] or [0]
    mean_wl = sum(word_lens) / len(word_lens)
    ttr = len(set(w.lower() for w in words)) / nw if nw else 0.0
    punct_density = sum(text.count(p) for p in _PUNCT) / nw if nw else 0.0
    digit_density = sum(c.isdigit() for c in text) / nc

    # F4: script structure (drives the fusion to the right regime under attack)
    classes = [_char_class(c) for c in chars]
    n_bangla = classes.count("bangla")
    n_latin = classes.count("latin")
    bangla_frac = n_bangla / nc
    latin_frac = n_latin / nc
    # script-switch rate over alphabetic runs (code-mixing signal)
    seq = [c for c in classes if c in ("bangla", "latin")]
    switches = sum(a != b for a, b in zip(seq, seq[1:], strict=False))
    switch_rate = switches / max(len(seq) - 1, 1)

    return {
        # F2
        "sty_n_words": float(nw),
        "sty_mean_sent_len": mean_sl,
        "sty_burstiness": burstiness,
        "sty_mean_word_len": mean_wl,
        "sty_ttr": ttr,
        "sty_distinct2": _distinct_n([w.lower() for w in words], 2),
        "sty_distinct3": _distinct_n([w.lower() for w in words], 3),
        "sty_yules_k": _yules_k([w.lower() for w in words]),
        "sty_punct_density": punct_density,
        "sty_digit_density": digit_density,
        "sty_hapax_ratio": _hapax_ratio(words),
        # F4
        "scr_bangla_frac": bangla_frac,
        "scr_latin_frac": latin_frac,
        "scr_switch_rate": switch_rate,
        "scr_log_nchars": math.log1p(nc),
    }


def _hapax_ratio(words: list[str]) -> float:
    if not words:
        return 0.0
    freqs = Counter(w.lower() for w in words)
    return sum(1 for f in freqs.values() if f == 1) / len(words)


F2_KEYS = [k for k in stylometry_features("a b c. d e f.") if k.startswith("sty_")]
F4_KEYS = [k for k in stylometry_features("a b c. d e f.") if k.startswith("scr_")]
