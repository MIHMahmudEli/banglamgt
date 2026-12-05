"""Script detection for Bangla / Latin / other via unicode ranges.

Used for: corpus filtering, generation QC, attack sanity.
"""

from __future__ import annotations

# Bengali block U+0980-U+09FF (covers Bangla + Assamese letters, Bengali digits)
_BENGALI = (0x0980, 0x09FF)
_LATIN_RANGES = ((0x0041, 0x005A), (0x0061, 0x007A))


def _char_class(ch: str) -> str:
    cp = ord(ch)
    if _BENGALI[0] <= cp <= _BENGALI[1]:
        return "bangla"
    for lo, hi in _LATIN_RANGES:
        if lo <= cp <= hi:
            return "latin"
    return "other"


def lang_profile(text: str) -> dict[str, float]:
    """Fraction of bangla / latin / other among alphabetic-script characters.

    Digits, punctuation, and whitespace are excluded from the denominator so that
    heavily punctuated social text is not misclassified. Returns all-zero profile
    for text with no script characters.
    """
    counts = {"bangla": 0, "latin": 0, "other": 0}
    for ch in text:
        if ch.isspace() or not ch.isalpha():
            continue
        counts[_char_class(ch)] += 1
    total = sum(counts.values())
    if total == 0:
        return {"bangla": 0.0, "latin": 0.0, "other": 0.0}
    return {k: round(v / total, 4) for k, v in counts.items()}


def is_bangla_dominant(text: str, threshold: float = 0.85) -> bool:
    return lang_profile(text)["bangla"] >= threshold


def is_latin_dominant(text: str, threshold: float = 0.80) -> bool:
    return lang_profile(text)["latin"] >= threshold
