"""Prompt construction with no-leakage topic conditioning.

The prompt receives only a topic (title or extracted keywords) and a target length —
never the human text itself. Template ids are versioned; changing wording = new id.
"""

from __future__ import annotations

import re
from collections import Counter

TEMPLATE_ID = "v1"

_DOMAIN_STYLE = {
    "news": "news article",
    "wiki": "encyclopedia article",
    "social_short": "short informal social media comment, casual everyday tone",
    "qa_blog": "blog post",
    "banglish": "customer review of a product bought from an online shop, casual tone",
}

_TEMPLATE = (
    "You are a fluent Bangla writer. Write a {style} in Bangla (বাংলা) about: {topic}. "
    "Length: about {n_words} words. Write naturally as a native speaker. "
    "Output only the Bangla text, with no preamble and no translation."
)

_BANGLISH_SUFFIX = (
    " Instead of Bangla script, write in romanized Bangla (Banglish) as commonly used in "
    "Facebook comments, naturally mixing occasional English words."
)

# minimal Bangla function-word stoplist for keyword extraction
_STOPWORDS = set(
    "এবং ও বা কিন্তু তবে যে যা এই সেই একটি একটা করে হয় হয়ে ছিল ছিলেন আছে নেই থেকে জন্য সঙ্গে সাথে "
    "তার তাদের তিনি তারা আমি আমরা আপনি তুমি সে এর মধ্যে পরে আগে হবে হচ্ছে করা হয়েছে দিয়ে নিয়ে "
    "কি না এক দুই আর যদি হলে বলে বলা যায় দেন দেয় কোনো কোন সব".split()
)
_WORD_RE = re.compile(r"[ঀ-৿]{2,}")


def extract_topic(text: str, title: str | None = None, k: int = 5) -> str:
    """Title if provided, else top-k frequent Bangla content words. Never returns
    raw sentences from the source text."""
    if title and title.strip():
        return title.strip()
    words = [w for w in _WORD_RE.findall(text) if w not in _STOPWORDS]
    top = [w for w, _ in Counter(words).most_common(k)]
    return ", ".join(top)


def build_prompt(domain: str, topic: str, n_words: int, banglish: bool = False) -> str:
    prompt = _TEMPLATE.format(style=_DOMAIN_STYLE[domain], topic=topic, n_words=n_words)
    if banglish:
        prompt += _BANGLISH_SUFFIX
    return prompt
