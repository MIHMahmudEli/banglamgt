"""Human detectability study, recomputed from all five returned workbooks (reviewer R1.7).

The submitted Table 17 reported a majority-vote accuracy of 0.614 and AI recall of 0.498,
which are impossible for 200 items (accuracy must be a multiple of 0.005, recall of 0.01),
and the confidence figure was drawn from three annotators only (600 of 1,000 judgements).
This script recomputes everything from the raw workbooks and checks those invariants.

Put the returned workbooks annotator_A.xlsx ... annotator_E.xlsx in annotation/ (or pass
--sheets). Reuses the reader and metrics of scripts/score_human_eval.py.

Writes results/revision/human_study_v2.json and the confidence figure
(results/revision/fig_confidence.pdf, or the path given with --fig).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import OUT, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from score_human_eval import _fleiss_kappa, _metrics, _read_sheet  # noqa: E402

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(ROOT / "annotation" / "key.csv"))
    ap.add_argument("--sheets", nargs="*", default=None)
    ap.add_argument("--fig", default=str(OUT / "fig_confidence.pdf"))
    args = ap.parse_args()

    paths = args.sheets or sorted(glob.glob(str(ROOT / "annotation" / "annotator_*.xlsx")))
    if len(paths) != 5:
        sys.exit(f"expected 5 workbooks, found {len(paths)}: {paths}")
    sheets = {re.search(r"annotator_([A-Za-z0-9]+)", Path(p).name).group(1): _read_sheet(p)
              for p in paths}
    names = sorted(sheets)
    key = {r["display_id"]: r for r in csv.DictReader(open(args.key, encoding="utf-8-sig"))}
    ids = [d for d in key if all(d in s for s in sheets.values())]
    for a, s in sheets.items():
        miss = sorted(set(key) - set(s))
        if miss:
            print(f"WARNING annotator {a}: {len(miss)} unlabelled items, e.g. {miss[:5]}")

    y = np.array([int(key[d]["true_label"]) for d in ids])
    dom = np.array([key[d]["domain"] for d in ids])
    G = np.stack([[sheets[a][d][0] for d in ids] for a in names])  # raters x items, 1 = AI
    C = np.stack([[sheets[a][d][1] for d in ids] for a in names])  # confidence 1-5
    S = np.where(G == 1, 1, -1) * C

    out: dict = {"n_items": len(ids), "n_annotators": len(names), "annotators": {}}
    for i, a in enumerate(names):
        out["annotators"][a] = _metrics(y, G[i], S[i])
    accs = np.array([m["accuracy"] for m in out["annotators"].values()])
    out["mean"] = {k: float(np.mean([m[k] for m in out["annotators"].values()]))
                   for k in ("accuracy", "ai_recall", "human_fpr", "auroc")}
    out["mean"]["sd_accuracy"] = float(accs.std(ddof=1))

    maj = (G.sum(axis=0) > len(names) / 2).astype(int)  # 5 raters: never a tie
    out["majority"] = _metrics(y, maj, S.mean(axis=0))
    votes = np.stack([len(names) - G.sum(axis=0), G.sum(axis=0)], axis=1)
    out["fleiss_kappa"] = _fleiss_kappa(votes)
    out["per_domain_majority"] = {
        d: _metrics(y[dom == d], maj[dom == d], S.mean(axis=0)[dom == d])
        for d in sorted(set(dom.tolist()))}

    correct = (G == y[None, :])
    conf = {}
    for c in range(1, 6):
        m = C.round() == c
        conf[c] = {"n": int(m.sum()), "accuracy": float(correct[m].mean()) if m.any() else None}
    out["by_confidence"] = conf

    # invariants the reviewer checked
    n = len(ids)
    n_ai, n_h = int(y.sum()), int((1 - y).sum())
    total = sum(v["n"] for v in conf.values())
    checks = {
        "judgements == items x raters": total == n * len(names),
        "majority accuracy is k/n": abs(out["majority"]["accuracy"] * n
                                        - round(out["majority"]["accuracy"] * n)) < 1e-9,
        "majority AI recall is k/n_ai": abs(out["majority"]["ai_recall"] * n_ai
                                            - round(out["majority"]["ai_recall"] * n_ai)) < 1e-9,
        "majority human FPR is k/n_h": abs(out["majority"]["human_fpr"] * n_h
                                           - round(out["majority"]["human_fpr"] * n_h)) < 1e-9,
    }
    out["checks"] = checks
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "human_study_v2.json").write_text(json.dumps(out, indent=2))

    print(f"items {n} (AI {n_ai}, human {n_h}); annotators {', '.join(names)}")
    print(f"{'rater':<10}{'acc':>7}{'AI rec':>8}{'H FPR':>8}{'AUROC':>8}")
    for a, m in out["annotators"].items():
        print(f"{a:<10}{m['accuracy']:>7.3f}{m['ai_recall']:>8.3f}{m['human_fpr']:>8.3f}"
              f"{m['auroc']:>8.3f}")
    for lab, m in (("mean", out["mean"]), ("majority", out["majority"])):
        print(f"{lab:<10}{m['accuracy']:>7.3f}{m['ai_recall']:>8.3f}{m['human_fpr']:>8.3f}"
              f"{m['auroc']:>8.3f}")
    print(f"accuracy SD {out['mean']['sd_accuracy']:.3f}; Fleiss kappa {out['fleiss_kappa']:.3f}")
    print("by confidence:", {c: (v["n"], v["accuracy"] and round(v["accuracy"], 3))
                             for c, v in conf.items()})
    for k, ok in checks.items():
        print(("OK   " if ok else "FAIL ") + k)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8})
    cs = [c for c in conf if conf[c]["n"]]
    acc = [conf[c]["accuracy"] for c in cs]
    fig, ax = plt.subplots(figsize=(3.4, 2.5), constrained_layout=True)
    ax.bar(cs, acc, color=BLUE, width=0.6, zorder=3)
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    for c, a in zip(cs, acc, strict=True):
        ax.annotate(f"{a:.2f}\nn={conf[c]['n']}", (c, a), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xlabel("Self-reported confidence (1-5)", color=INK)
    ax.set_ylabel("Accuracy of the judgements", color=INK)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2)
    fig.savefig(args.fig)
    print("wrote", args.fig, "and", OUT / "human_study_v2.json")


if __name__ == "__main__":
    main()
