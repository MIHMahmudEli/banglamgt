"""qa_blog loader — mC4 Bangla (allenai/c4, config bn, ODC-BY) filtered to blog
platforms by URL (3.7% of the stream, probed 2026-07-08). URL filtering keeps this
domain genuinely blog-flavored and distinct from `news` (mC4 is otherwise news-heavy).
"""

from __future__ import annotations

import re
from collections.abc import Iterator

SOURCE_ID = "mc4-bn-blogs"

_BLOG_URL = re.compile(
    r"blogspot|wordpress|/blog|somewhereinblog|techtunes|bissoy|roar\.media"
    r"|shopnobaz|amarblog|istishon|banglablog|medium\.com",
    re.I,
)
# web boilerplate lines: nav menus, site names, share bars
_JUNK_LINE = re.compile(r"^[\s|>»·–-]*$|Home\s|»|\|.*\||Share|Facebook|Twitter", re.I)


def _strip_boilerplate(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    kept = [ln for ln in lines if len(ln.split()) >= 5 and not _JUNK_LINE.search(ln)]
    return " ".join(kept)


def iter_articles(limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", "bn", split="train", streaming=True)
    n = 0
    for row in ds:
        if not _BLOG_URL.search(row.get("url") or ""):
            continue
        yield {"title": "", "text": _strip_boilerplate(row["text"]), "source_id": SOURCE_ID}
        n += 1
        if limit is not None and n >= limit:
            return
