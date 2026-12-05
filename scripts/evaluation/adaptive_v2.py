"""Adaptive attack on SARD-lite, re-run on the canonical split (split_v2), CPU.

The submitted manuscript described this experiment as run on the SARD test split, but the
original script (scripts/adaptive_attack.py) scored the 200 human-study items with a threshold
set on those same items. This script applies the *same* perturbation (copied verbatim from
scripts/adaptive_attack.py: romanized-spelling jitter, sentence-boundary smoothing) to the
split_v2 test machine texts and evaluates SARD-lite (trained with the extra human documents)
with its validation-calibrated 1%-FPR threshold. SARD-full is not evaluated because its
scoring-LM features would have to be recomputed on the perturbed texts (GPU).

Protocols: clean native-script (native humans vs perturbed clean machine) and script-matched
transliteration (rule-romanized humans vs perturbed romanized machine). Humans are never
perturbed.

Output: results/revision/adaptive_v2.csv
"""

from __future__ import annotations

import random
import re

import numpy as np
import pandas as pd

from common import OUT, SEED, bootstrap_auroc, load_corpus, load_split, threshold_at_fpr
from sard_v2 import CONFIGS, add_style, fit, romanized_humans


def perturb_adaptive(text: str, rng: random.Random) -> str:  # verbatim from adaptive_attack.py
    words = text.split()
    if not words:
        return text
    perturbed_words = []
    for w in words:
        w_sub = w
        if rng.random() < 0.15:
            w_sub = w_sub.replace("ee", "i").replace("oo", "u").replace("bh", "v")
        if rng.random() < 0.10:
            w_sub = w_sub.replace("sh", "s").replace("ch", "c")
        perturbed_words.append(w_sub)
    joined = " ".join(perturbed_words)
    sents = re.split(r'[.!?।]\s*', joined)
    if len(sents) > 2:
        new_sents = []
        for i, s in enumerate(sents):
            if not s:
                continue
            if i % 2 == 1 and rng.random() < 0.5:
                new_sents.append(s + ",")
            else:
                new_sents.append(s + ".")
        joined = " ".join(new_sents)
    return joined


def main() -> None:
    df = load_corpus("t1").merge(load_split()[["sample_id", "split", "tier"]], on="sample_id")
    df["synthetic_control"] = False
    df = pd.concat([df, romanized_humans(df)], ignore_index=True)
    feats = CONFIGS["SARD-lite"]
    clean, native = df.attack == "clean", df.domain != "banglish"
    tr = add_style(df[clean & (df.split == "train")])
    model = fit(tr, feats)
    val_h = add_style(df[clean & (df.split == "val") & (df.label == 0) & native])
    tau = threshold_at_fpr(model.predict_proba(val_h[feats])[:, 1], 0.01)

    te = df[df.split == "test"]
    groups = {
        "clean_native": (te[clean & (te.label == 0) & native],
                         te[clean & (te.label == 1) & native]),
        "translit_romanized_rule": (te[(te.attack == "translit") & (te.label == 0)],
                                    te[(te.attack == "translit") & (te.label == 1)]),
    }
    rng = random.Random(SEED)
    rows = []
    for prot, (neg, pos) in groups.items():
        sn = model.predict_proba(add_style(neg)[feats])[:, 1]
        adv = pos.assign(text=[perturb_adaptive(t, rng) for t in pos.text])
        for cond, p in [("unmodified", pos), ("adaptive", adv)]:
            sp = model.predict_proba(add_style(p)[feats])[:, 1]
            y = np.r_[np.zeros(len(sn)), np.ones(len(sp))]
            a, lo, hi = bootstrap_auroc(y, np.r_[sn, sp], n=500)
            rows.append(dict(protocol=prot, condition=cond, n_neg=len(sn), n_pos=len(sp),
                             auroc=a, ci_lo=lo, ci_hi=hi, tpr_at_val1=float((sp > tau).mean()),
                             fpr_at_val1=float((sn > tau).mean())))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "adaptive_v2.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
