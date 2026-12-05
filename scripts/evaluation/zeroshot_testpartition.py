"""Zero-shot check restricted to the split_v2 test partition (Section 3.6, CPU).

Qwen2.5-7B Fast-DetectGPT on test texts only, threshold calibrated on validation native-script
humans (1% FPR): clean native-script, romanized machine against rule-romanized test humans
(the 28 test controls plus the romanized test documents of sard_v2.romanized_humans) and
against organic Banglish test humans.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from common import load_split, threshold_at_fpr
from eval_zeroshot_scriptmatched import load


def main() -> None:
    part = load_split()[["sample_id", "split"]].rename(columns={"sample_id": "sid0",
                                                                "split": "part"})
    d = load("qwen7b")
    d["sid0"] = d.sample_id.str.replace("-translit", "", regex=False)
    d = d.merge(part, on="sid0", how="left")
    cl, tr = d[d.split == "clean"], d[d.split == "atk_translit"]
    det = "fastdetectgpt"
    val_h = cl[(cl.label == 0) & (cl.domain != "banglish") & (cl.part == "val")]
    tau = threshold_at_fpr(val_h[det].values, 0.01)
    te = cl[cl.part == "test"]
    h_nat = te[(te.label == 0) & (te.domain != "banglish")]
    m_nat = te[(te.label == 1) & (te.domain != "banglish")]
    h_org = te[(te.label == 0) & (te.domain == "banglish")]
    tt = tr[tr.part == "test"]
    h_rule, m_rom = tt[tt.label == 0], tt[tt.label == 1]

    def auc(neg, pos):
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        return roc_auc_score(y, np.r_[neg[det].values, pos[det].values])

    print(f"n: native humans {len(h_nat)}, native machine {len(m_nat)}, rule-romanized humans "
          f"{len(h_rule)}, romanized machine {len(m_rom)}, organic Banglish {len(h_org)}")
    print(f"AUROC clean {auc(h_nat, m_nat):.3f}, rule-romanized {auc(h_rule, m_rom):.3f}, "
          f"organic {auc(h_org, m_rom):.3f}; TPR romanized at 1% FPR "
          f"{100 * (m_rom[det].values > tau).mean():.1f}%")


if __name__ == "__main__":
    main()
