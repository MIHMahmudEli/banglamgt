"""Build a human corpus file from a source.

Usage: python scripts/build_corpus.py --config configs/corpus/wiki_t0.yaml
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date

from banglamgt.corpus.clean import clean_document
from banglamgt.utils.io import read_yaml_config, write_jsonl
from banglamgt.utils.scriptcheck import lang_profile
from banglamgt.utils.seeding import set_seed


def iter_source(source: str, scan_limit: int | None):
    if source == "wikipedia":
        from banglamgt.corpus.sources.wikipedia import iter_articles
    elif source == "news":
        from banglamgt.corpus.sources.news import iter_articles
    elif source == "sentnob":
        from banglamgt.corpus.sources.sentnob import iter_articles
    elif source == "banglishrev":
        from banglamgt.corpus.sources.banglishrev import iter_articles
    elif source == "web_blog":
        from banglamgt.corpus.sources.web_blog import iter_articles
    else:
        raise ValueError(f"unknown source: {source}")
    return iter_articles(limit=scan_limit)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = read_yaml_config(args.config)
    set_seed(cfg.get("seed", 20260707))

    stats: Counter = Counter()
    rows = []
    for doc in iter_source(cfg["source"], cfg.get("scan_limit")):
        stats["scanned"] += 1
        text = clean_document(
            doc["text"],
            track=cfg.get("track", "bn"),
            stats=stats,
            min_words=cfg.get("min_words", 100),
            max_words=cfg.get("max_words", 500),
            min_sentences=cfg.get("min_sentences", 3),
        )
        if text is None:
            continue
        i = len(rows)
        rows.append(
            {
                "sample_id": f"{cfg['domain']}-human-{i:06d}",
                "text": text,
                "title": doc.get("title") or None,  # topic source for generation
                "label": 0,
                "domain": cfg["domain"],
                "lang_profile": lang_profile(text),
                "n_words": len(text.split()),
                "n_chars": len(text),
                "source": doc["source_id"],
                "generator": None,
                "gen_config_hash": None,
                "attack": None,
                "parent_id": None,
                "attack_meta": None,
                "created": date.today().isoformat(),
            }
        )
        if len(rows) >= cfg["target_count"]:
            break

    out = write_jsonl(rows, cfg["output"], producing_config=cfg)
    print(f"wrote {len(rows)} docs -> {out}")
    print("filter stats:", dict(stats))


if __name__ == "__main__":
    main()
