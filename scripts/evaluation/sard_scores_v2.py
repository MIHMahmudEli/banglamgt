"""Per-text SARD scores on the split_v2 validation and test partitions (for figures).

Loads the models saved by sard_v2.py (results/.../models/*.txt) instead of retraining, rebuilds
the features of the validation and test texts exactly as sard_v2.py does (including the
romanized human documents), and writes sard_v2_scores.parquet. As a check, it recomputes two
AUROCs of sard_v2.csv from the saved scores and stops if they differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import OUT, load_corpus, load_split
from sard_v2 import F1, F3, add_style, lm_features, romanized_humans

MODELS = {"sard_full": "sard-full", "sard_lite": "sard-lite",
          "sard_lite_extra": "sard-lite_plus_extra"}


def main() -> None:
    import json

    import lightgbm as lgb

    corpus = load_corpus("t1")
    split = load_split()[["sample_id", "split", "tier"]]
    df = corpus.merge(split, on="sample_id", how="inner")
    df["synthetic_control"] = False
    df = pd.concat([df, romanized_humans(df)], ignore_index=True)
    df = df[df.split.isin(["val", "test"])].reset_index(drop=True)
    print(f"featurising {len(df)} validation/test texts")
    df = add_style(df)
    df = df.merge(lm_features(), on="sample_id", how="left")
    has_lm = df[F1 + F3].notna().all(axis=1)

    out = df[["sample_id", "split", "tier", "attack", "label", "domain", "generator",
              "n_words", "synthetic_control"]].copy()
    taus = {}
    for col, fname in MODELS.items():
        meta = json.loads((OUT / "models" / f"{fname}.json").read_text())
        booster = lgb.Booster(model_file=str(OUT / "models" / f"{fname}.txt"))
        ok = has_lm if col == "sard_full" else pd.Series(True, index=df.index)
        s = np.full(len(df), np.nan)
        s[ok.values] = booster.predict(df.loc[ok, meta["features"]])
        out[col] = s
        taus[col] = meta["threshold_val_1pct_fpr"]
    out.attrs["thresholds"] = taus

    # check against sard_v2.csv (SARD-lite+extra, test partition)
    te = out[out.split == "test"]
    clean, nat = te.attack == "clean", te.domain != "banglish"
    h_nat = te[clean & (te.label == 0) & nat]
    m_nat = te[clean & (te.label == 1) & nat]
    rom = te[te.attack == "translit"]
    ref = pd.read_csv(OUT / "sard_v2.csv").set_index(["detector", "protocol"]).auroc
    for proto, neg, pos in [("clean_native", h_nat, m_nat),
                            ("translit_romanized_rule", rom[rom.label == 0], rom[rom.label == 1])]:
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        auc = roc_auc_score(y, np.r_[neg.sard_lite_extra, pos.sard_lite_extra])
        want = ref[("SARD-lite+extra", proto)]
        print(f"check {proto}: {auc:.4f} vs sard_v2.csv {want:.4f}")
        if abs(auc - want) > 1e-6:
            raise SystemExit("saved models do not reproduce sard_v2.csv")
    out.to_parquet(OUT / "sard_v2_scores.parquet", index=False)
    (OUT / "sard_v2_thresholds.json").write_text(json.dumps(taus, indent=2))
    print("wrote", OUT / "sard_v2_scores.parquet")


if __name__ == "__main__":
    main()
