"""Sensitivity of the trained detectors to near-duplicate leakage between train and test (CPU).

near_duplicate_audit.py found test texts whose character 5-gram Jaccard similarity to a
training text is at least 0.8 (mostly near-identical Banglish-generated reviews and the Claude
refusals, written for an empty product slot; one human social-media post occurs twice).

  python dedup_sensitivity.py --build-list      -> results/v2/dedup_excluded_ids.csv
  R=results/v2
  export BANGLAMGT_EXCLUDE=$R/dedup_excluded_ids.csv BANGLAMGT_OUT=$R/sens_dedup
  BANGLAMGT_RUNS=$R/encoders_v2 python eval_encoders_v2.py
  python sard_v2.py; python sard_v2_extra.py
  python dedup_sensitivity.py                   -> results/v2/sens_dedup/dedup_sensitivity.csv

The list holds the leaked test texts and every test text descending from them; training and
validation data are unchanged, so the encoders need no retraining.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import OUT, load_corpus, load_split
from near_duplicate_audit import shingle_matrix

THR = 0.8
S = OUT / "sens_dedup"


def build_list() -> None:
    df = load_corpus("t0").merge(load_split()[["sample_id", "split"]], on="sample_id")
    clean = df[df.attack == "clean"]
    leaked = []
    for lab in (0, 1):
        d = clean[clean.label == lab].reset_index(drop=True)
        X = shingle_matrix(d.text.tolist())
        size = np.asarray(X.sum(1)).ravel()
        inter = (X @ X.T).tocoo()
        m = inter.row < inter.col
        r, c, v = inter.row[m], inter.col[m], inter.data[m]
        k = v / (size[r] + size[c] - v) >= THR
        for a, b in zip(r[k], c[k]):
            pa, pb = d.split[a], d.split[b]
            if pa == "test" and pb == "train":
                leaked.append(d.sample_id[a])
            if pb == "test" and pa == "train":
                leaked.append(d.sample_id[b])
    leaked = set(leaked)
    desc = df[(df.split == "test") & (df.root_id.isin(leaked) | df.parent_id.isin(leaked))]
    out = df[df.sample_id.isin(leaked | set(desc.sample_id))][
        ["sample_id", "domain", "generator", "attack", "label", "split"]].sort_values("sample_id")
    out.to_csv(OUT / "dedup_excluded_ids.csv", index=False)
    print(f"{len(leaked)} leaked test texts, {len(out)} excluded with descendants")
    print(out.groupby(["label", "domain", "attack"]).size().to_string())


def compare() -> None:
    rows = []
    a = pd.read_csv(OUT / "encoders_v2_summary.csv")
    b = pd.read_csv(S / "encoders_v2_summary.csv")
    m = a.merge(b, on=["model", "protocol"], suffixes=("_rep", "_dedup"))
    for _, r in m.iterrows():
        for col in ("auroc", "tpr_at_tau", "fpr_at_tau"):
            rows.append(dict(detector=r.model, protocol=r.protocol, metric=col,
                             reported=r[f"{col}_rep"], dedup=r[f"{col}_dedup"],
                             n_neg_dedup=r.n_neg_dedup, n_pos_dedup=r.n_pos_dedup))
    for f in ("sard_v2.csv", "sard_v2_extra.csv"):
        a, b = pd.read_csv(OUT / f), pd.read_csv(S / f)
        keys = [c for c in ("detector", "analysis", "config", "protocol") if c in a.columns]
        assert not a.duplicated(keys).any(), f"{f}: keys {keys} not unique"
        m = a.merge(b, on=keys, suffixes=("_rep", "_dedup"))
        for _, r in m.iterrows():
            for col in ("auroc", "tpr_at_val1", "fpr_at_val1"):
                if f"{col}_rep" in m:
                    rows.append(dict(detector=" ".join(str(r[k]) for k in keys if k != "protocol"),
                                     protocol=r.protocol, metric=col, reported=r[f"{col}_rep"],
                                     dedup=r[f"{col}_dedup"], n_neg_dedup=r.get("n_neg_dedup"),
                                     n_pos_dedup=r.get("n_pos_dedup")))
    res = pd.DataFrame(rows)
    res["diff"] = res.dedup - res.reported
    res.to_csv(S / "dedup_sensitivity.csv", index=False)
    ch = res[res["diff"].abs() > 0.0005]
    print(f"{len(ch)} of {len(res)} values change by more than 0.0005; largest |diff| by metric:")
    print(res.assign(ad=res["diff"].abs()).groupby("metric").ad.max().round(4).to_string())
    pd.set_option("display.width", 220, "display.max_rows", 300)
    print(ch.reindex(ch["diff"].abs().sort_values(ascending=False).index).head(40).round(4).to_string(index=False))


if __name__ == "__main__":
    build_list() if "--build-list" in sys.argv else compare()
