"""SentNoB loader (domain: social_short) — Bangla social media comments, long tail only.

comments are short (median 12w); we keep the >=30w tail (~1.6K docs) as an
explicit short-text stress subset. Cite Islam et al. (Findings EMNLP 2021).
"""

from __future__ import annotations

from collections.abc import Iterator

SOURCE_ID = "sentnob-social"


def iter_articles(limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("khondoker/SentNoB", split="train", streaming=True)
    n = 0
    for row in ds:
        text = str(row.get("Data") or "")
        yield {"title": "", "text": text, "source_id": SOURCE_ID}
        n += 1
        if limit is not None and n >= limit:
            return
