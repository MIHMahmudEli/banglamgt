"""Cleaning pipeline (stages: normalize -> boilerplate -> PII -> length ->
script -> quality). Returns None when a document is rejected; reasons are counted so
filter-stage statistics can be reported in the paper (table T1)."""

from __future__ import annotations

import re
from collections import Counter

from banglamgt.utils.scriptcheck import lang_profile
from banglamgt.utils.textnorm import n_words, normalize, sentences

_PHONE_RE = re.compile(r"(?:\+?88)?01[3-9]\d{8}")  # BD mobile numbers
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_READMORE_RE = re.compile(r"আরও পড়ুন[:।]?.*?(?=\n|$)")

MIN_WORDS, MAX_WORDS = 100, 500
MIN_SENTENCES = 3
BANGLA_THRESHOLD = 0.85
LATIN_THRESHOLD = 0.80
SPAM_5GRAM_RATIO = 0.20


# high-frequency romanized-Bangla words that essentially never occur in English text
_BANGLISH_MARKERS = frozenset(
    "bhalo valo onek khub ami amar tumi apni kore korte korchi hoyeche hobe bhai apu "
    "dam taka jinis kintu abar sathe diye pore kharap moto tai eta eita ekta kono kichu "
    "onk vlo chilo dorkar lagbe lage peyechi pelam dilo dise dibo nai nei ache asche "
    "khubi darun oshadharon jotil".split()
)


def _banglish_marker_count(text: str) -> int:
    words = {w.strip(".,!?()'\"").lower() for w in text.split()}
    return len(words & _BANGLISH_MARKERS)


def _spam_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 10:
        return 0.0
    grams = [" ".join(words[i : i + 5]) for i in range(len(words) - 4)]
    counts = Counter(grams)
    repeated = sum(c for c in counts.values() if c > 1)
    return repeated / len(grams)


def clean_document(
    raw_text: str,
    track: str = "bn",
    stats: Counter | None = None,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    min_sentences: int = MIN_SENTENCES,
) -> str | None:
    """Clean one document; return cleaned text or None (rejected).

    track: "bn" (Bangla script), "banglish" (romanized), or "mixed" (organic
    bn+en code-mixed). Short-form domains (social_short, banglish)
    pass relaxed min_words/min_sentences per the configured length bands.
    """
    stats = stats if stats is not None else Counter()

    text = normalize(raw_text)
    text = _READMORE_RE.sub(" ", text).strip()

    if _EMAIL_RE.search(text) or _PHONE_RE.search(text):
        stats["reject_pii"] += 1
        return None

    nw = n_words(text)
    if not (min_words <= nw <= max_words):
        # over-long docs get truncated at a sentence boundary instead of rejected
        if nw > max_words:
            kept: list[str] = []
            total = 0
            for s in sentences(text):
                total += n_words(s)
                if total > max_words:
                    break
                kept.append(s)
            text = " ".join(kept)
            nw = n_words(text)
        if not (min_words <= nw <= max_words):
            stats["reject_length"] += 1
            return None

    profile = lang_profile(text)
    if track == "bn" and profile["bangla"] < BANGLA_THRESHOLD:
        stats["reject_script"] += 1
        return None
    if track == "banglish" and profile["latin"] < LATIN_THRESHOLD:
        stats["reject_script"] += 1
        return None
    if track == "mixed":
        if not (profile["latin"] >= 0.15 and profile["bangla"] <= 0.85):
            stats["reject_script"] += 1
            return None
        # pure English also satisfies the latin threshold — require evidence of
        # Bangla: script chars OR romanized-Bangla marker words
        if profile["bangla"] < 0.05 and _banglish_marker_count(text) < 2:
            stats["reject_pure_english"] += 1
            return None

    if len(sentences(text)) < min_sentences:
        stats["reject_too_few_sentences"] += 1
        return None
    if _spam_ratio(text) > SPAM_5GRAM_RATIO:
        stats["reject_spam"] += 1
        return None

    stats["accepted"] += 1
    return text
