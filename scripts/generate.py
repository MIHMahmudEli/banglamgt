"""Run AI text generation for one generator over one or more domain corpora.

Usage:
  python scripts/generate.py --generator llama8b --domains wiki news --tier t0 --limit 50
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from banglamgt.generation.base import GenConfig
from banglamgt.generation.runner import run_generation
from banglamgt.utils.io import read_jsonl
from banglamgt.utils.registry import GENERATORS
from banglamgt.utils.seeding import set_seed


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--generator",
        required=True,
        choices=["gemini", "llama8b", "gptoss", "mistral", "gpt4omini", "claude"],
    )
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--tier", default="t0")
    ap.add_argument("--limit", type=int, default=None, help="max generations per domain")
    ap.add_argument("--out", default="data/generated")
    args = ap.parse_args()
    set_seed()

    import banglamgt.generation.api_clients  # noqa: F401 — populates registry

    gen = GENERATORS.get(args.generator)()
    for domain in args.domains:
        human = read_jsonl(f"data/human/{domain}_{args.tier}.jsonl")
        summary = run_generation(
            gen,
            human,
            domain,
            args.out,
            GenConfig(),
            banglish=(domain == "banglish"),  # romanized/mixed output for this track
            limit=args.limit,
        )
        print(f"{args.generator}/{domain}: {summary}")


if __name__ == "__main__":
    main()
