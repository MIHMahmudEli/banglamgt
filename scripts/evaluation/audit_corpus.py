"""Audit benchmark lineage: tiers, parent links, attack coverage, length gap."""

from __future__ import annotations

import pandas as pd

from common import DATA, load_corpus, read_jsonl

t0 = {r["sample_id"]: r for f in (DATA / "human").glob("*_t0.jsonl") for r in read_jsonl(f)}
t1 = {r["sample_id"]: r for f in (DATA / "human").glob("*_t1.jsonl") for r in read_jsonl(f)}
shared = set(t0) & set(t1)
print(f"human t0={len(t0)} t1={len(t1)} shared ids={len(shared)} "
      f"identical text={sum(t0[k]['text'] == t1[k]['text'] for k in shared)}")

df = load_corpus("t0")
print("\ncounts by attack x label")
print(pd.crosstab(df.attack, df.label, margins=True))
gen = df[(df.attack == "clean") & (df.label == 1)]
print("\nmachine parents found among t0 human:", gen.parent_id.isin(t0).mean().round(4))
print("machine texts per human root:", gen.groupby("root_id").size().value_counts().sort_index().to_dict())
atk = df[df.attack != "clean"]
print("attacked rows whose root is a t0 human doc:", atk.root_id.isin(t0).mean().round(4))
print("\nmedian words, clean, by domain x label")
print(df[df.attack == "clean"].pivot_table(index="domain", columns="label", values="n_words",
                                           aggfunc="median"))
