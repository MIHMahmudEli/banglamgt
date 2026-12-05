"""Apply an attack to generated (and human-control) T0 files.

Usage:
  python scripts/attack.py --attack translit --generators gptoss mistral --domains wiki news
Writes data/attacked/{attack}/{generator}/{domain}.jsonl with parent linkage.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from banglamgt.utils.io import read_jsonl, write_jsonl
from banglamgt.utils.registry import ATTACKS
from banglamgt.utils.scriptcheck import lang_profile
from banglamgt.utils.seeding import set_seed
from banglamgt.utils.textnorm import n_words

BN_DOMAINS = ["wiki", "news", "qa_blog", "social_short"]  # attacks apply to bn-script text


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, choices=["translit", "codemix", "paraphrase"])
    ap.add_argument("--generators", nargs="+", required=True)
    ap.add_argument("--domains", nargs="+", default=BN_DOMAINS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    rng = set_seed()

    import banglamgt.attacks.codemix  # noqa: F401
    import banglamgt.attacks.paraphrase  # noqa: F401
    import banglamgt.attacks.transliterate  # noqa: F401 — populate registry

    atk = ATTACKS.get(args.attack)()
    for gen in args.generators:
        for domain in args.domains:
            # "human" = attacked-human control set (proves attacks target
            # AI signal, not any text)
            src = (
                Path(f"data/human/{domain}_t0.jsonl")
                if gen == "human"
                else Path(f"data/generated/{gen}/{domain}.jsonl")
            )
            out = Path(f"data/attacked/{args.attack}/{gen}/{domain}.jsonl")
            if not src.exists():
                print(f"skip (no source): {src}")
                continue
            rows_in = read_jsonl(src)[: args.limit or None]
            rows_out, n_fail = [], 0
            for r in rows_in:
                res = atk.attack(r["text"], rng)
                if not res.ok:
                    n_fail += 1
                    continue
                row = dict(r)
                row.update(
                    {
                        "sample_id": f"{r['sample_id']}-{args.attack}",
                        "text": res.text,
                        "attack": args.attack,
                        "parent_id": r["sample_id"],
                        "attack_meta": res.meta,
                        "lang_profile": lang_profile(res.text),
                        "n_words": n_words(res.text),
                        "n_chars": len(res.text),
                        "created": date.today().isoformat(),
                    }
                )
                rows_out.append(row)
            write_jsonl(rows_out, out, producing_config={"attack": args.attack, "gen": gen})
            print(
                f"{args.attack}/{gen}/{domain}: kept {len(rows_out)}/{len(rows_in)} (fail {n_fail})"
            )


if __name__ == "__main__":
    main()
