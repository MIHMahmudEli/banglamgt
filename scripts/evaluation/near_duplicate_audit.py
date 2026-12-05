"""Exact near-duplicate audit of the released corpus.

Computes the exact Jaccard similarity of character 5-gram shingle sets for every pair of
documents within a group (human core, human extra, human core+extra, clean machine), and
reports the number of pairs at or above 0.8 and the largest similarity. Exact Jaccard is
used instead of a MinHash estimate, so the result has no approximation error.

    python near_duplicate_audit.py  ->  results/v2/near_duplicate_audit.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import sparse

from common import OUT, load_corpus

K, THR = 5, 0.8


def shingle_matrix(texts: list[str]) -> sparse.csr_matrix:
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, t in enumerate(texts):
        t = " ".join(t.split())
        sh = {t[j:j + K] for j in range(max(1, len(t) - K + 1))}
        for g in sh:
            rows.append(i)
            cols.append(vocab.setdefault(g, len(vocab)))
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(texts), len(vocab)))


def audit(df: pd.DataFrame) -> dict:
    X = shingle_matrix(df.text.tolist())
    size = np.asarray(X.sum(1)).ravel()
    inter = (X @ X.T).tocoo()
    m = inter.row < inter.col
    r, c, v = inter.row[m], inter.col[m], inter.data[m]
    jac = v / (size[r] + size[c] - v)
    order = np.lexsort((c, r, -jac))[:5]  # ties broken by document order (deterministic)
    return {"n_docs": len(df), "n_pairs": len(df) * (len(df) - 1) // 2,
            "pairs_ge_0.8": int((jac >= THR).sum()), "pairs_ge_0.5": int((jac >= 0.5).sum()),
            "max_jaccard": round(float(jac.max()), 4) if len(jac) else 0.0,
            "top_pairs": [[df.sample_id.iloc[r[i]], df.sample_id.iloc[c[i]], round(float(jac[i]), 4)]
                          for i in order]}


def main() -> None:
    core = load_corpus("t0")
    core = core[core.attack == "clean"]
    hum = core[core.label == 0].reset_index(drop=True)
    mac = core[core.label == 1].reset_index(drop=True)
    res = {"method": f"exact Jaccard of character {K}-gram shingle sets, threshold {THR}",
           "human_core": audit(hum), "machine_clean": audit(mac)}
    try:
        extra = load_corpus("t1")
        extra = extra[(extra.attack == "clean") & (extra.label == 0)]
        extra = extra[~extra.sample_id.isin(hum.sample_id)].reset_index(drop=True)
        if len(extra):
            res["human_extra"] = audit(extra)
            res["human_core_plus_extra"] = audit(pd.concat([hum, extra], ignore_index=True))
    except Exception as e:  # noqa: BLE001
        res["human_extra"] = f"not loaded: {e}"
    (OUT / "near_duplicate_audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
