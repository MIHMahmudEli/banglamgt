"""Canonical, parent-grouped split shared by every detector family and seed (split_v2).

Unit of assignment = a human source document together with every text that descends from it
(its topic-matched machine texts and all attacked variants of either). Groups are assigned
70/15/15 to train/val/test within each domain, so no near-duplicate of a training text can
reach validation or test. Attacked texts inherit their group's partition; downstream code
trains on clean train rows only and evaluates attacks only on test-partition rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import DOMAINS, SEED, SPLIT_FILE, load_corpus

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def main() -> None:
    # t1 is a superset of t0 (identical texts for the shared 1,000 ids). The 1,000 t0
    # documents are the topic sources of every machine text ("core"); the remaining 4,000
    # t1 documents have no machine counterpart and serve as additional human negatives
    # ("extra"), which makes 1%-FPR thresholds estimable on hundreds of human texts.
    df = load_corpus("t1")
    t0_ids = set(load_corpus("t0").query("attack == 'clean' and label == 0").sample_id)
    roots = df[(df.attack == "clean") & (df.label == 0)][["sample_id", "domain"]]
    roots = roots.assign(tier=np.where(roots.sample_id.isin(t0_ids), "core", "extra"))
    rng = np.random.default_rng(SEED)
    assign: dict[str, str] = {}
    for tier in ("core", "extra"):
        for dom in DOMAINS:
            ids = roots[(roots.tier == tier) & (roots.domain == dom)].sample_id
            ids = ids.sort_values().to_numpy()
            ids = ids[rng.permutation(len(ids))]
            n_tr = round(len(ids) * FRACTIONS["train"])
            n_va = round(len(ids) * FRACTIONS["val"])
            for i, sid in enumerate(ids):
                assign[sid] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    df["split"] = df.root_id.map(assign)
    df["tier"] = np.where(df.root_id.isin(t0_ids), "core", "extra")
    assert df.split.notna().all(), "every text must descend from a human root"
    # leakage guard: each root lives in exactly one partition
    assert (df.groupby("root_id").split.nunique() == 1).all()

    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cols = ["sample_id", "root_id", "tier", "domain", "generator", "attack", "label", "n_words",
            "split"]
    df[cols].sort_values(["split", "root_id", "sample_id"]).to_csv(SPLIT_FILE, index=False)

    tab = df.assign(cls=np.where(df.label == 1, "machine", "human")).pivot_table(
        index=["tier", "attack", "cls"], columns="split", values="sample_id", aggfunc="count",
        fill_value=0)[["train", "val", "test"]]
    tab["total"] = tab.sum(axis=1)
    print(tab)
    print(f"\nwrote {SPLIT_FILE} ({len(df)} rows)")
    tab.to_csv(SPLIT_FILE.with_name("split_v2_counts.csv"))


if __name__ == "__main__":
    main()
