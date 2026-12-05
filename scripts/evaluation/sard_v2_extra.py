"""SARD feature-group ablation and generalisation on the canonical split (split_v2), CPU.

Re-runs, on split_v2 and with validation-calibrated thresholds, the analyses that the submitted
manuscript reported on the old SARD partition:
  * feature-group ablation of SARD-full (drop one group / single group), core tier;
  * leave-one-generator-out: train without generator g (clean train rows), test on g's test
    machine texts against the test human documents;
  * cross-domain transfer: train on News only, test on every other domain's test partition.
Evaluation protocols are those of sard_v2.py (clean, paraphrase, script-matched transliteration
with rule-romanized human documents as negatives).

Output: results/v2/sard_v2_extra.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import OUT, bootstrap_auroc, load_corpus, load_split, threshold_at_fpr
from sard_v2 import F1, F2, F3, F4, add_style, fit, lm_features, romanized_humans

GROUPS = {"F1": F1, "F2": F2, "F3": F3, "F4": F4}
ABLATIONS = {"SARD-full (F1-F4)": F1 + F2 + F3 + F4, "SARD-lite (F2+F4)": F2 + F4}
for g in GROUPS:
    ABLATIONS[f"without {g}"] = [f for k, v in GROUPS.items() if k != g for f in v]
for g in ("F1", "F2", "F3", "F4"):
    ABLATIONS[f"{g} only"] = GROUPS[g]


def auc_row(name, protocol, sn, sp, tau, **extra):
    y = np.r_[np.zeros(len(sn)), np.ones(len(sp))]
    a, lo, hi = bootstrap_auroc(y, np.r_[sn, sp], n=500)
    return dict(analysis=extra.pop("analysis"), config=name, protocol=protocol, n_neg=len(sn),
                n_pos=len(sp), auroc=a, ci_lo=lo, ci_hi=hi,
                tpr_at_val1=float((sp > tau).mean()), fpr_at_val1=float((sn > tau).mean()),
                **extra)


def main() -> None:
    df = load_corpus("t1").merge(load_split()[["sample_id", "split", "tier"]], on="sample_id")
    df["synthetic_control"] = False
    df = pd.concat([df, romanized_humans(df)], ignore_index=True)
    df = df[df.tier == "core"]  # SARD-full needs scoring-LM features (core tier only)
    df = add_style(df).merge(lm_features(), on="sample_id", how="left")
    df = df[df[F1 + F3].notna().all(axis=1)]
    clean, native = df.attack == "clean", df.domain != "banglish"
    te = df[df.split == "test"]
    h_nat = te[(te.attack == "clean") & (te.label == 0) & (te.domain != "banglish")]
    m_cl = te[(te.attack == "clean") & (te.label == 1)]
    m_nat = m_cl[m_cl.domain != "banglish"]
    m_par = te[(te.attack == "paraphrase") & (te.label == 1)]
    m_tr = te[(te.attack == "translit") & (te.label == 1)]
    h_tr = te[(te.attack == "translit") & (te.label == 0)]
    rows = []

    def P(m, feats, d):
        return m.predict_proba(d[feats])[:, 1] if len(d) else np.array([])

    # ---- feature-group ablation ------------------------------------------------------------
    tr = df[clean & (df.split == "train")]
    val_h = df[clean & (df.split == "val") & (df.label == 0) & native]
    for name, feats in ABLATIONS.items():
        m = fit(tr, feats)
        tau = threshold_at_fpr(P(m, feats, val_h), 0.01)
        for prot, neg, pos in [("clean_native", h_nat, m_nat), ("paraphrase", h_nat, m_par),
                               ("translit_romanized_rule", h_tr, m_tr)]:
            rows.append(auc_row(name, prot, P(m, feats, neg), P(m, feats, pos), tau,
                                analysis="ablation", n_features=len(feats)))

    # ---- leave-one-generator-out (SARD-full and SARD-lite) ---------------------------------
    for name, feats in [("SARD-full", F1 + F2 + F3 + F4), ("SARD-lite", F2 + F4)]:
        for gen in ["gptoss", "mistral", "llama8b", "claude"]:
            trg = tr[(tr.label == 0) | (tr.generator != gen)]
            m = fit(trg, feats)
            tau = threshold_at_fpr(P(m, feats, val_h), 0.01)
            neg = te[(te.attack == "clean") & (te.label == 0)]
            neg = neg[neg.domain.isin(m_cl[m_cl.generator == gen].domain.unique())]
            pos = m_cl[m_cl.generator == gen]
            rows.append(auc_row(name, f"logo_{gen}", P(m, feats, neg), P(m, feats, pos), tau,
                                analysis="leave_one_generator_out"))

    # ---- cross-domain: train on News only -------------------------------------------------
    for name, feats in [("SARD-full", F1 + F2 + F3 + F4), ("SARD-lite", F2 + F4)]:
        trd = tr[tr.domain == "news"]
        m = fit(trd, feats)
        vh = val_h[val_h.domain == "news"]
        tau = threshold_at_fpr(P(m, feats, vh), 0.01)
        for dom in ["news", "wiki", "qa_blog", "social_short", "banglish"]:
            t = te[(te.attack == "clean") & (te.domain == dom)]
            rows.append(auc_row(name, f"news_to_{dom}", P(m, feats, t[t.label == 0]),
                                P(m, feats, t[t.label == 1]), tau, analysis="cross_domain"))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "sard_v2_extra.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(res.drop(columns=["ci_lo", "ci_hi"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
