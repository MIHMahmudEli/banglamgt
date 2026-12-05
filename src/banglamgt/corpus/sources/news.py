"""Bangla news loader (domain: news) — XL-Sum bengali config (BBC Bangla articles).

License: CC BY-NC-SA 4.0 — research use OK, cite Hasan et al. (ACL Findings 2021).
Titles are kept: they become generation topics.
"""

from __future__ import annotations

from collections.abc import Iterator

SOURCE_ID = "xlsum-bn-bbc"


def iter_articles(limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    # xlsum is a legacy script dataset (unsupported since datasets 5.0) — use HF's
    # auto-converted parquet mirror instead
    ds = load_dataset(
        "parquet",
        data_files="hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/bengali/train/*.parquet",
        split="train",
        streaming=True,
    )
    n = 0
    for row in ds:
        yield {"title": row.get("title", ""), "text": row["text"], "source_id": SOURCE_ID}
        n += 1
        if limit is not None and n >= limit:
            return
