"""Bangla-aware text normalization.

Core normalization is dependency-free; indic-nlp-library canonicalization is applied
when installed (corpus extra) and skipped otherwise — callers get consistent behavior
either way for whitespace/unicode basics.
"""

from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_WS_RE = re.compile(r"\s+")
# Bangla sentence terminator (dari) plus standard terminators
SENT_SPLIT_RE = re.compile(r"(?<=[।!?\.])\s+")


def normalize(text: str, strip_urls: bool = True) -> str:
    text = unicodedata.normalize("NFC", text)
    try:
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

        text = IndicNormalizerFactory().get_normalizer("bn").normalize(text)
    except ImportError:
        pass
    if strip_urls:
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]


def n_words(text: str) -> int:
    return len(text.split())
