"""Shared loaders for the revision analyses.

All paths are relative to the repository root. The benchmark data are expected under
``data/benchmark/`` (a local snapshot of the Hugging Face dataset) unless ``BANGLAMGT_DATA`` is set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BANGLAMGT_DATA", ROOT / "data" / "benchmark"))
OUT = Path(os.environ.get("BANGLAMGT_OUT", ROOT / "results" / "v2"))
# Optional sensitivity analyses: a CSV with a ``sample_id`` column lists texts to drop
# everywhere (corpus, cached scores, stored predictions).
_EXCLUDE = (set(pd.read_csv(os.environ["BANGLAMGT_EXCLUDE"]).sample_id)
            if os.environ.get("BANGLAMGT_EXCLUDE") else set())


def drop_excluded(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df.sample_id.isin(_EXCLUDE)].reset_index(drop=True) if _EXCLUDE else df
SPLIT_FILE = ROOT / "splits" / "split_v2.csv"
SEED = 20260707
ATTACKS = ["paraphrase", "backtrans", "codemix", "translit"]
DOMAINS = ["wiki", "news", "qa_blog", "social_short", "banglish"]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(tier: str = "t0") -> pd.DataFrame:
    """Every benchmark text with its lineage.

    Columns: sample_id, text, label, domain, generator, attack ('clean' for originals),
    parent_id, root_id (the human source document the text descends from), n_words.
    """
    rows: list[dict] = []
    for f in sorted((DATA / "human").glob(f"*_{tier}.jsonl")):
        for r in read_jsonl(f):
            rows.append({**r, "attack": "clean", "generator": "human"})
    for f in sorted((DATA / "generated").glob("*/*.jsonl")):
        if f.name.startswith("_"):
            continue
        for r in read_jsonl(f):
            rows.append({**r, "attack": "clean"})
    for f in sorted((DATA / "attacked").glob("*/*/*.jsonl")):
        atk = f.parts[-3]
        for r in read_jsonl(f):
            rows.append({**r, "attack": atk, "generator": r.get("generator") or "human"})
    df = pd.DataFrame(rows)
    df = df.drop_duplicates("sample_id", keep="last").reset_index(drop=True)
    parent = dict(zip(df.sample_id, df.parent_id, strict=True))

    def root(sid: str) -> str:
        seen = 0
        while isinstance(parent.get(sid), str) and seen < 5:
            sid = parent[sid]
            seen += 1
        return sid

    df["root_id"] = df.sample_id.map(root)
    df["n_words"] = df.text.str.split().str.len()
    df["label"] = df.label.astype(int)
    return drop_excluded(df[
        ["sample_id", "text", "label", "domain", "generator", "attack", "parent_id", "root_id",
         "n_words"]
    ])


def load_split() -> pd.DataFrame:
    return pd.read_csv(SPLIT_FILE)


def bootstrap_auroc(y: np.ndarray, s: np.ndarray, n: int = 1000, seed: int = SEED):
    """AUROC with a percentile bootstrap 95% CI (stratified by class)."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    stats = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        stats.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


def threshold_at_fpr(human_scores: np.ndarray, fpr: float = 0.01) -> float:
    """Smallest threshold whose FPR on the given human scores is <= fpr (score > thr = AI)."""
    return float(np.quantile(np.asarray(human_scores), 1 - fpr, method="higher"))
