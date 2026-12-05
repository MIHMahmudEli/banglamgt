"""Evaluate encoders retrained on split_v2 (train_encoders_v2.py), baseline and augmented.

Reads results/v2/encoders_v2/<run>/predictions.parquet. All protocols use the test
partition of split_v2 only. Threshold tau = 1% FPR on clean native-script validation humans,
frozen across protocols.

Protocols (negatives vs positives):
  clean_native      native-script humans vs native-script machine
  paraphrase / backtrans / codemix   native humans vs attacked machine
  legacy_native     native humans vs romanized machine (diagnostic: script confound)
  romanized_rule    rule-romanized humans (synthetic + attacked controls) vs romanized machine
  romanized_org     organic Banglish humans vs romanized machine
  romanized_all     both romanized human sets vs romanized machine
  banglish_native   organic Banglish humans vs Banglish-generated machine
  mixed_pool        every test human vs every clean or romanized machine text

Outputs: results/v2/encoders_v2_per_run.csv, encoders_v2_summary.csv
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import drop_excluded, OUT, bootstrap_auroc, threshold_at_fpr

# BANGLAMGT_RUNS: read the runs from elsewhere (sensitivity analyses write to another OUT)
ROOT_RUNS = Path(os.environ.get("BANGLAMGT_RUNS", OUT / "encoders_v2"))


def evaluate(run: str, p: pd.DataFrame) -> list[dict]:
    va, te = p[p.split == "val"], p[p.split == "test"]
    clean = te.attack == "clean"
    bgl = te.domain == "banglish"
    h_nat = te[clean & ~bgl & (te.label == 0)]
    m_nat = te[clean & ~bgl & (te.label == 1)]
    h_org = te[clean & bgl & (te.label == 0)]
    m_bgl = te[clean & bgl & (te.label == 1)]
    m_rom = te[(te.attack == "translit") & (te.label == 1)]
    h_rule = te[((te.attack == "translit") & (te.label == 0))
                | (te.attack == "translit_synthetic_human")]
    tau = threshold_at_fpr(va[(va.attack == "clean") & (va.domain != "banglish")
                              & (va.label == 0)].prob_ai.values, 0.01)
    prot = {
        "clean_native": (h_nat, m_nat),
        "paraphrase": (h_nat, te[(te.attack == "paraphrase") & (te.label == 1)]),
        "backtrans": (h_nat, te[(te.attack == "backtrans") & (te.label == 1)]),
        "codemix": (h_nat, te[(te.attack == "codemix") & (te.label == 1)]),
        "legacy_native": (h_nat, m_rom),
        "romanized_rule": (h_rule, m_rom),
        "romanized_org": (h_org, m_rom),
        "romanized_all": (pd.concat([h_rule, h_org]), m_rom),
        "banglish_native": (h_org, m_bgl),
        "mixed_pool": (pd.concat([h_nat, h_org, h_rule]), pd.concat([m_nat, m_bgl, m_rom])),
    }
    rows = []
    for name, (neg, pos) in prot.items():
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        s = np.r_[neg.prob_ai.values, pos.prob_ai.values]
        a, lo, hi = bootstrap_auroc(y, s, n=500)
        rows.append(dict(run=run, protocol=name, n_neg=len(neg), n_pos=len(pos), auroc=a,
                         ci_lo=lo, ci_hi=hi, tpr_at_tau=float((pos.prob_ai > tau).mean()),
                         fpr_at_tau=float((neg.prob_ai > tau).mean())))
    for name, grp in [("native", h_nat), ("romanized_rule", h_rule), ("organic_banglish", h_org)]:
        rows.append(dict(run=run, protocol=f"human FPR [{name}]", n_neg=len(grp), n_pos=0,
                         auroc=np.nan, fpr_at_tau=float((grp.prob_ai > tau).mean())))
    return rows


def main() -> None:
    rows = []
    for f in sorted(ROOT_RUNS.glob("*/predictions.parquet")):
        rows += evaluate(f.parent.name, drop_excluded(pd.read_parquet(f)))
    res = pd.DataFrame(rows)
    res["model"] = res.run.str.replace(r"_s\d+$", "", regex=True)
    res.to_csv(OUT / "encoders_v2_per_run.csv", index=False)
    summ = res.groupby(["model", "protocol"], sort=False).agg(
        n_runs=("run", "nunique"), auroc=("auroc", "mean"), auroc_sd=("auroc", "std"),
        tpr_at_tau=("tpr_at_tau", "mean"), fpr_at_tau=("fpr_at_tau", "mean"),
        n_neg=("n_neg", "mean"), n_pos=("n_pos", "mean")).round(4)
    summ.to_csv(OUT / "encoders_v2_summary.csv")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(summ.to_string())


if __name__ == "__main__":
    main()
