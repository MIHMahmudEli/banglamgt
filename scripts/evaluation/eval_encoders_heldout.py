"""Re-evaluate the submitted fine-tuned encoder runs without attack-variant leakage.

Uses the saved per-sample predictions of the submitted runs (each run's own clean test
split). For every attacked text we recover its parent; only children of parents that were
in that run's held-out clean test split are kept ("held-out"). The submitted protocol
("legacy") is recomputed for reference.

Protocols for transliteration (Reviewer 1.1 / Reviewer 2.2):
  legacy_native  : native-script clean test humans vs ALL romanized machine texts (submitted)
  heldout_native : native-script clean test humans vs romanized machine children of held-out parents
  romanized_rule : rule-romanized human controls vs rule-romanized machine (both held-out)
  romanized_org  : organic Banglish human (test) vs rule-romanized machine (held-out)
  romanized_all  : rule-romanized + organic Banglish humans vs rule-romanized machine
  mixed_pool     : all test humans (native, organic Banglish, rule-romanized) vs
                   clean test machine + held-out romanized machine
FPRs are reported at the 1%-FPR threshold calibrated on clean native-script test humans.
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, OUT, bootstrap_auroc, drop_excluded, threshold_at_fpr

PRED = DATA / "predictions"


def parent_of(sid: str) -> str:
    return sid.rsplit("-", 1)[0]


def evaluate_run(path: Path) -> list[dict]:
    run = path.stem
    p = drop_excluded(pd.read_parquet(path))
    p["is_human_src"] = p.sample_id.str.contains("-human-")
    clean = p[p.split == "clean"]
    test_ids = set(clean.sample_id)
    hum = clean[clean.true_label == 0]
    hum_native = hum[hum.domain != "banglish"]
    hum_org = hum[hum.domain == "banglish"]
    ai_clean = clean[clean.true_label == 1]
    tau = threshold_at_fpr(hum_native.prob_ai.values, 0.01)

    rows: list[dict] = []

    def add(protocol, attack, neg, pos):
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        s = np.r_[neg, pos]
        auc, lo, hi = bootstrap_auroc(y, s, n=500)
        rows.append(dict(run=run, attack=attack, protocol=protocol, n_neg=len(neg),
                         n_pos=len(pos), auroc=auc, ci_lo=lo, ci_hi=hi,
                         tpr_at_tau=float((pos > tau).mean()) if len(pos) else np.nan,
                         fpr_at_tau=float((neg > tau).mean()) if len(neg) else np.nan))

    add("clean", "clean", hum.prob_ai.values, ai_clean.prob_ai.values)
    add("clean_native_only", "clean", hum_native.prob_ai.values,
        ai_clean[ai_clean.domain != "banglish"].prob_ai.values)
    add("banglish_native_generation", "clean", hum_org.prob_ai.values,
        ai_clean[ai_clean.domain == "banglish"].prob_ai.values)

    for atk in ["paraphrase", "backtrans", "codemix", "translit"]:
        a = p[p.split == f"atk_{atk}"].copy()
        a["parent"] = a.sample_id.map(parent_of)
        a["heldout"] = a.parent.isin(test_ids)
        ai_all = a[~a.is_human_src]
        ai_ho = ai_all[ai_all.heldout]
        ctrl_ho = a[a.is_human_src & a.heldout]
        rows.append(dict(run=run, attack=atk, protocol="leak_share", n_neg=0,
                         n_pos=len(ai_all), auroc=np.nan,
                         tpr_at_tau=1 - len(ai_ho) / max(len(ai_all), 1)))
        add("legacy_native", atk, hum.prob_ai.values, ai_all.prob_ai.values)
        add("heldout_native", atk, hum.prob_ai.values, ai_ho.prob_ai.values)
        if atk in ("translit", "codemix"):
            add(f"{atk}_rule_controls", atk, ctrl_ho.prob_ai.values, ai_ho.prob_ai.values)
        if atk == "translit":
            add("romanized_org", atk, hum_org.prob_ai.values, ai_ho.prob_ai.values)
            add("romanized_all", atk,
                np.r_[hum_org.prob_ai.values, ctrl_ho.prob_ai.values], ai_ho.prob_ai.values)
            add("mixed_pool", atk, np.r_[hum.prob_ai.values, ctrl_ho.prob_ai.values],
                np.r_[ai_clean.prob_ai.values, ai_ho.prob_ai.values])
    return rows


def main() -> None:
    files = [Path(f) for f in sorted(glob.glob(str(PRED / "*.parquet")))
             if Path(f).stem.startswith(("TASK", "ABL"))]
    rows = [r for f in files for r in evaluate_run(f)]
    df = pd.DataFrame(rows)
    df["model"] = df.run.str.extract(r"(xlmr|banglabert|mdeberta)")[0]
    df["family"] = np.where(df.run.str.startswith("ABL"), "epoch_ablation", "main")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "encoders_heldout_per_run.csv", index=False)
    main_runs = df[df.family == "main"]
    agg = main_runs.groupby(["model", "attack", "protocol"])[
        ["n_neg", "n_pos", "auroc", "tpr_at_tau", "fpr_at_tau"]].agg(["mean", "std"]).round(4)
    agg.to_csv(OUT / "encoders_heldout_summary.csv")
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print(agg[[("n_neg", "mean"), ("n_pos", "mean"), ("auroc", "mean"), ("auroc", "std"),
               ("tpr_at_tau", "mean"), ("fpr_at_tau", "mean")]])


if __name__ == "__main__":
    main()
