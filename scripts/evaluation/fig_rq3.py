"""Figure for RQ3 (revised manuscript): fragmentation vs transliteration robustness.

(a) Six tokenizers (BLOOM/BLOOMZ merged): Fast-DetectGPT AUROC on romanized machine text against
    native-script humans (script-mismatched) and rule-romanized humans (script-matched), versus
    fragmentation on native-script machine text (split_v2 test partition).
(b) BPE-dropout for fixed Qwen2.5-7B and BLOOM-7B: script-matched Fast-DetectGPT AUROC versus
    tokens per word of the romanized machine text.

Reads results/v2/{rq3_fragmentation_by_text,zeroshot_scriptmatched,rq3_dropout_summary}.csv
Writes figures/rev_rq3.pdf (folder set by BANGLAMGT_FIG), or the path given as the first argument
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import OUT, ROOT

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
NAMES = {"bloom7b": "BLOOM/Z", "xglm": "XGLM", "mgpt": "mGPT", "qwen7b": "Qwen2.5",
         "mistral7b": "Mistral", "gpt2large": "GPT-2 L"}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))


def main() -> None:
    frag = pd.read_csv(OUT / "rq3_fragmentation_by_text.csv")
    frag = frag[frag.group == "native_machine"].set_index("backbone").tokens_per_word
    z = pd.read_csv(OUT / "zeroshot_scriptmatched.csv")
    z = z[z.detector == "fastdetectgpt"].pivot(index="backbone", columns="protocol",
                                               values="auroc")
    z.loc["bloom7b"] = z.loc[["bloom7b", "bloomz7b"]].mean()  # one tokenizer, one point
    z = z.drop(index="bloomz7b").loc[frag.index]
    d = pd.read_csv(OUT / "rq3_dropout_summary.csv")
    d = d[(d.detector == "fastdetectgpt") & (d.protocol == "romanized_rule")]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)

    style(a)
    for col, colr, mk, lab in [("legacy_native", ORANGE, "s", "vs native-script humans"),
                               ("romanized_rule", BLUE, "o", "vs rule-romanized humans")]:
        a.scatter(frag.values, z[col].values, s=36, color=colr, marker=mk, zorder=3,
                  edgecolor="white", linewidth=1.5, label=lab)
    offs = {"bloom7b": (2, 7, "center"), "xglm": (4, -11, "left"), "mgpt": (0, 7, "center"),
            "qwen7b": (0, -13, "center"), "mistral7b": (4, 7, "left"),
            "gpt2large": (0, -12, "center")}
    for bb, x in frag.items():
        dx, dy, ha = offs[bb]
        a.annotate(NAMES[bb], (x, z.loc[bb, "romanized_rule"]), xytext=(dx, dy),
                   textcoords="offset points", ha=ha, fontsize=7, color=INK2)
    a.set_xlabel("Tokens per word on Bangla script", color=INK)
    a.set_ylabel("Fast-DetectGPT AUROC\n(romanized machine text)", color=INK)
    a.set_ylim(0, 1)
    a.set_title("(a) Across tokenizers", loc="left", fontsize=9, color=INK)
    a.legend(frameon=False, fontsize=7, loc="upper right")

    style(b)
    for m, colr, mk, lab in [("qwen7b", BLUE, "o", "Qwen2.5-7B"), ("bloom7b", ORANGE, "s",
                                                                   "BLOOM-7B")]:
        s = d[d.model == m].sort_values("dropout")
        b.plot(s.frag_romanized, s.auroc, color=colr, linewidth=2, marker=mk, markersize=6,
               markeredgecolor="white", markeredgewidth=1.2, label=lab, zorder=3)
        last = s.iloc[-1]
        b.annotate(lab, (last.frag_romanized, last.auroc), xytext=(6, 7 if m == "qwen7b" else -10),
                   textcoords="offset points", va="center", fontsize=7, color=INK)
    b.set_xlabel("Tokens per word on romanized machine text", color=INK)
    b.set_ylabel("AUROC vs rule-romanized humans", color=INK)
    b.set_ylim(0, 1)
    b.set_xlim(2.3, 6.4)
    b.set_title("(b) BPE-dropout, fixed model", loc="left", fontsize=9, color=INK)
    b.legend(frameon=False, fontsize=7, loc="lower left")

    figdir = Path(os.environ.get("BANGLAMGT_FIG", ROOT / "figures"))
    figdir.mkdir(parents=True, exist_ok=True)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else figdir / "rev_rq3.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
