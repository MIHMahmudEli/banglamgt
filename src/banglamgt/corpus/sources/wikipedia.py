"""Bangla Wikipedia loader (domain: wiki). Streams the wikimedia/wikipedia HF dump —
no full download needed. License: CC BY-SA (redistributable)."""

from __future__ import annotations

import re
from collections.abc import Iterator

SOURCE_ID = "bnwiki-20231101"
_HEADING_RE = re.compile(r"^=+\s.*\s=+$", re.MULTILINE)
# sections that are boilerplate, not prose
_CUT_SECTIONS = re.compile(
    r"\n(তথ্যসূত্র|বহিঃসংযোগ|আরও দেখুন|গ্রন্থপঞ্জি|পাদটীকা)\n.*",
    re.DOTALL,
)


def iter_articles(limit: int | None = None) -> Iterator[dict]:
    """Yield {"title", "text", "source_id"} for lead+body prose of bn Wikipedia."""
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.bn", split="train", streaming=True)
    n = 0
    for row in ds:
        text = _CUT_SECTIONS.sub("", row["text"])
        text = _HEADING_RE.sub("", text)
        yield {"title": row["title"], "text": text, "source_id": SOURCE_ID}
        n += 1
        if limit is not None and n >= limit:
            return
