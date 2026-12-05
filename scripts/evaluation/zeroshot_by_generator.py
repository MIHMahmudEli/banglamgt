"""Zero-shot detection of clean native-script text by generator (Table 9 of the revised manuscript).

Fast-DetectGPT, log-perplexity and log-rank (Qwen2.5-7B scorer) on the clean machine texts of the
four native-script domains of each generator, against the 800 native-script core human texts.
AUROC with the percentile bootstrap CI of common.bootstrap_auroc.

Output: results/v2/zeroshot_by_generator.csv
"""
import numpy as np
import pandas as pd

from common import OUT, bootstrap_auroc, load_corpus
from eval_zeroshot_scriptmatched import load


def main() -> None:
    d = load("qwen7b")
    clean = d[d.split == "clean"]
    gen = load_corpus("t0").set_index("sample_id").generator
    clean = clean.assign(generator=clean.sample_id.map(gen))
    native = clean[clean.domain != "banglish"]
    humans = native[native.label == 0]
    rows = []
    for g, m in native[native.label == 1].groupby("generator"):
        y = np.r_[np.zeros(len(humans)), np.ones(len(m))]
        for det in ("logppl", "logrank", "fastdetectgpt"):
            auc, lo, hi = bootstrap_auroc(y, np.r_[humans[det].values, m[det].values])
            rows.append({"generator": g, "detector": det, "n_neg": len(humans), "n_pos": len(m),
                         "auroc": auc, "ci_lo": lo, "ci_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "zeroshot_by_generator.csv", index=False)
    print(out[out.detector == "fastdetectgpt"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
