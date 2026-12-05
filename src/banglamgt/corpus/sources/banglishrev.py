"""BanglishRev loader (track: banglish/code-mixed) — e-commerce reviews with organic
bn+en mixing. Text lives in the nested per-product `Reviews[].Review Content` field
(probed 2026-07-08). Length filtering happens in clean.py (band 30-192w)."""

from __future__ import annotations

from collections.abc import Iterator

SOURCE_ID = "banglishrev-ecom"
_DATA_FILE = (
    "hf://datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset/"
    "reviews v1.json"
)


def iter_articles(limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("json", split="train", streaming=True, data_files=_DATA_FILE)
    n = 0
    for product in ds:
        for rev in product.get("Reviews") or []:
            text = str(rev.get("Review Content") or "")
            if not text:
                continue
            yield {"title": "", "text": text, "source_id": SOURCE_ID}
            n += 1
            if limit is not None and n >= limit:
                return
