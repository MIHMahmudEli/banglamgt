"""Build the blinded human-detectability annotation kit (human-floor study).

Samples a stratified, class-balanced set of CLEAN texts (human vs AI, across domains),
shuffles and blinds them, and writes identical labeling sheets for two annotators plus a
hidden answer key. Annotators guess human/AI + confidence; scoring is done by
scripts/score_human_eval.py once the sheets come back filled.

Usage:
  python scripts/build_human_eval.py --per-cell 20 --seed 20260711
Writes annotation/{items.csv, key.csv}. items.csv is the blinded item list (display_id +
text) consumed by scripts/build_xlsx.py to build the annotator workbooks; key.csv is the
hidden answer key used by scripts/score_human_eval.py.
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

from banglamgt.utils.io import read_jsonl
from banglamgt.utils.seeding import set_seed

DOMAINS = ["wiki", "news", "qa_blog", "social_short", "banglish"]
MIN_WORDS = 3  # drop truncated/empty fragments; keep short social text otherwise
OUT = Path("annotation")


def load_clean() -> dict[str, dict[int, list[dict]]]:
    """domain -> label(0=human,1=AI) -> rows."""
    pool: dict[str, dict[int, list[dict]]] = {d: {0: [], 1: []} for d in DOMAINS}
    for f in glob.glob("data/human/*_t0.jsonl"):
        for r in read_jsonl(f):
            if r["domain"] in pool and len(r["text"].split()) >= MIN_WORDS:
                pool[r["domain"]][0].append(r)
    for f in glob.glob("data/generated/*/*.jsonl"):
        if Path(f).name.startswith("_"):
            continue
        for r in read_jsonl(f):
            if r["domain"] in pool and len(r["text"].split()) >= MIN_WORDS:
                pool[r["domain"]][1].append(r)
    return pool


def sample_ai_across_generators(rows: list[dict], k: int, rng) -> list[dict]:
    """Pick k AI rows spread as evenly as possible over generators."""
    by_gen: dict[str, list[dict]] = {}
    for r in rows:
        by_gen.setdefault(r.get("generator") or "unknown", []).append(r)
    for g in by_gen:
        rng.shuffle(by_gen[g])
    picked: list[dict] = []
    gens = sorted(by_gen)
    i = 0
    while len(picked) < k and any(by_gen.values()):
        g = gens[i % len(gens)]
        if by_gen[g]:
            picked.append(by_gen[g].pop())
        i += 1
    return picked[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=20, help="items per (domain,class)")
    ap.add_argument("--seed", type=int, default=20260711)
    args = ap.parse_args()
    rng = set_seed(args.seed)

    pool = load_clean()
    items: list[dict] = []
    print(f"{'domain':<14}{'human avail':>12}{'ai avail':>10}{'picked/side':>13}")
    for d in DOMAINS:
        humans = pool[d][0][:]
        rng.shuffle(humans)
        h_pick = humans[: args.per_cell]
        a_pick = sample_ai_across_generators(pool[d][1], args.per_cell, rng)
        n = min(len(h_pick), len(a_pick))  # keep class balance if a side is short
        h_pick, a_pick = h_pick[:n], a_pick[:n]
        for r in h_pick + a_pick:
            items.append(r)
        print(f"{d:<14}{len(pool[d][0]):>12}{len(pool[d][1]):>10}{n:>13}")

    rng.shuffle(items)
    OUT.mkdir(exist_ok=True)

    # blinded item list (text source for build_xlsx) + hidden answer key
    with (OUT / "items.csv").open("w", newline="", encoding="utf-8-sig") as itf, \
         (OUT / "key.csv").open("w", newline="", encoding="utf-8-sig") as kf:
        iw, kw = csv.writer(itf), csv.writer(kf)
        iw.writerow(["display_id", "domain", "text"])
        kw.writerow(["display_id", "true_label", "true_class", "domain", "generator",
                     "orig_sample_id"])
        for i, r in enumerate(items, 1):
            did = f"item_{i:03d}"
            iw.writerow([did, r["domain"], r["text"].replace("\n", " ").strip()])
            kw.writerow([did, r["label"], "AI" if r["label"] == 1 else "Human",
                         r["domain"], r.get("generator") or "", r["sample_id"]])

    print(f"\nwrote {len(items)} blinded items to {OUT}/ (items.csv + key.csv). "
          f"Build workbooks with: python scripts/build_xlsx.py --annotators N")


if __name__ == "__main__":
    main()
