"""Zero-shot detectors under script-matched transliteration protocols.

Zero-shot detectors are not trained, so train/test leakage does not apply; all scored texts
are used. Score convention: higher = more machine-like (verified on the clean split).

Protocols:
  legacy_native  : native-script human (4 Bangla-script domains) vs romanized machine (submitted)
  romanized_rule : rule-romanized human controls (n=197) vs rule-romanized machine; same
                   romanizer and same four domains on both sides
  romanized_org  : organic Banglish human (n=200, BanglishRev) vs rule-romanized machine
  banglish_native: organic Banglish human vs machine text generated directly in Banglish
  mixed_pool     : native + organic Banglish + rule-romanized human vs clean + romanized machine
  paraphrase_parents: native-script human vs the clean machine texts that were paraphrased
Thresholds (1% FPR) are calibrated on native-script clean humans of the split_v2 validation
partition (120 texts) and frozen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import drop_excluded, DATA, OUT, bootstrap_auroc, load_corpus, load_split, threshold_at_fpr

BACKBONES = ["qwen7b", "bloom7b", "bloomz7b", "gpt2large", "mgpt", "xglm", "mistral7b"]
DETECTORS = ["logppl", "logrank", "fastdetectgpt"]


def load(bb: str) -> pd.DataFrame:
    """Scores of one backbone. scores_zs_extra_<bb>.parquet holds the scores added in the
    revision: the rule-romanized val/test human documents (split tag atk_translit_rule, the same
    texts as romanized_humans() in sard_v2.py), and back-translated and code-mixed texts for the
    backbones that had not scored them, all at the standard 1,024-token setting. It replaces the
    earlier Qwen2.5-7B code-mixing file (scores_codemix_qwen7b.parquet), which was scored with
    512-token truncation."""
    parts = [DATA / "scores" / f"scores_{bb}.parquet",
             DATA / "scores" / f"scores_zs_extra_{bb}.parquet"]
    df = pd.concat([pd.read_parquet(p) for p in parts if p.exists()], ignore_index=True)
    df = df.drop_duplicates("sample_id", keep="first")
    df.loc[df.split == "atk_translit_rule", "split"] = "atk_translit"
    return drop_excluded(df)


def main() -> None:
    rows = []
    val_ids = set(load_split().query("split == 'val'").sample_id)
    corpus = load_corpus("t1")
    para_parents = set(corpus[corpus.attack == "paraphrase"].parent_id)  # clean machine texts
    for bb in BACKBONES:
        df = load(bb)
        clean = df[df.split == "clean"]
        h_val = clean[(clean.label == 0) & (clean.domain != "banglish")
                      & clean.sample_id.isin(val_ids)]
        h_native = clean[(clean.label == 0) & (clean.domain != "banglish")]
        h_org = clean[(clean.label == 0) & (clean.domain == "banglish")]
        m_clean = clean[clean.label == 1]
        tr = df[df.split == "atk_translit"]
        h_rule, m_rom = tr[tr.label == 0], tr[tr.label == 1]
        cm = df[df.split == "atk_codemix"]
        for det in DETECTORS:
            tau = threshold_at_fpr(h_val[det].values, 0.01)  # validation humans (split_v2)
            protos = {
                "clean_native": (h_native, m_clean[m_clean.domain != "banglish"]),
                "banglish_native": (h_org, m_clean[m_clean.domain == "banglish"]),
                "legacy_native": (h_native, m_rom),
                "romanized_rule": (h_rule, m_rom),
                "romanized_org": (h_org, m_rom),
                "romanized_all": (pd.concat([h_rule, h_org]), m_rom),
                "mixed_pool": (pd.concat([h_native, h_org, h_rule]), pd.concat([m_clean, m_rom])),
            }
            # the clean machine texts that were paraphrased (3 of 5 generators), for a like-for-like
            # comparison with the paraphrase attack
            protos["paraphrase_parents"] = (h_native, m_clean[m_clean.sample_id.isin(para_parents)])
            for atk in ("paraphrase", "backtrans"):
                a = df[(df.split == f"atk_{atk}") & (df.label == 1)]
                if len(a):
                    protos[atk] = (h_native, a)
            if len(cm):
                protos["codemix_legacy"] = (h_native, cm[cm.label == 1])
                protos["codemix_rule"] = (cm[cm.label == 0], cm[cm.label == 1])
            for name, (neg, pos) in protos.items():
                y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
                s = np.r_[neg[det].values, pos[det].values]
                ok = ~np.isnan(s)
                auc, lo, hi = bootstrap_auroc(y[ok], s[ok], n=300)
                rows.append(dict(backbone=bb, detector=det, protocol=name, n_neg=len(neg),
                                 n_pos=len(pos), auroc=auc, ci_lo=lo, ci_hi=hi,
                                 tpr_at_tau=float((pos[det].values > tau).mean()),
                                 fpr_at_tau=float((neg[det].values > tau).mean())))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "zeroshot_scriptmatched.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 300)
    piv = out.pivot_table(index=["backbone", "detector"], columns="protocol", values="auroc")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
