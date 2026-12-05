"""Rebuild the SentNoB-derived texts that are not redistributed, and verify them.

SentNoB (Islam et al., 2021) is licensed CC BY-ND 4.0, so the cleaned Social-domain documents
and their romanized controls are not included in the Hugging Face dataset. This script
rebuilds them from the public SentNoB release with the benchmark's own (deterministic)
pipeline and checks every text against the SHA-256 hashes published in
``restricted/sentnob_derived_sha256.csv``.

Usage (after downloading the dataset to data/benchmark):
    pip install -e ".[corpus]"
    python scripts/regenerate_restricted.py --data data/benchmark
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(cmd: list[str], cwd: Path) -> None:
    env_path = str(ROOT / "src")
    subprocess.run(cmd, cwd=cwd, check=True,
                   env={**__import__("os").environ, "PYTHONPATH": env_path})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/benchmark", type=Path)
    args = ap.parse_args()
    data = args.data.resolve()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data" / "human").mkdir(parents=True)
        # 1) Social-domain human documents, T0 (200) and T1 (1,000)
        for tier in ("t0", "t1"):
            cfg = yaml.safe_load((ROOT / f"configs/corpus/social_short_{tier}.yaml").read_text(
                encoding="utf-8"))
            cfg["output"] = str(tmp / "data" / "human" / f"social_short_{tier}.jsonl")
            cfg_path = tmp / f"social_short_{tier}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            run([sys.executable, str(ROOT / "scripts/build_corpus.py"), "--config",
                 str(cfg_path)], cwd=tmp)
        # 2) romanized human controls: the attack consumes one random stream across the four
        #    native-script domains in order, so all four are regenerated and only Social kept
        for dom in ("wiki", "news", "qa_blog"):
            shutil.copy(data / "human" / f"{dom}_t0.jsonl", tmp / "data" / "human")
        run([sys.executable, str(ROOT / "scripts/attack.py"), "--attack", "translit",
             "--generators", "human", "--limit", "50"], cwd=tmp)

        out_files = {
            "human/social_short_t0.jsonl": tmp / "data/human/social_short_t0.jsonl",
            "human/social_short_t1.jsonl": tmp / "data/human/social_short_t1.jsonl",
            "attacked/translit/human/social_short.jsonl":
                tmp / "data/attacked/translit/human/social_short.jsonl",
        }
        expected: dict[str, dict[str, str]] = {}
        with open(data / "restricted" / "sentnob_derived_sha256.csv", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                expected.setdefault(row["file"], {})[row["sample_id"]] = row["sha256_utf8"]

        ok = True
        for rel, path in out_files.items():
            rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
            exp = expected[rel]
            match = sum(exp.get(r["sample_id"]) == sha(r["text"]) for r in rows)
            print(f"{rel}: {match}/{len(exp)} texts match the published hashes")
            ok &= match == len(exp)
            dest = data / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, dest)
        n_withheld = sum(len(v) for k, v in expected.items() if k not in out_files)
        print(f"not regenerable (LLM code-mix rewrites of Social human texts): {n_withheld}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
