"""Additional manuscript figures, drawn only from the released data and result files.

  rev_corpus_generators   clean machine texts per generator and domain (corpus)
  rev_corpus_lengths      text length in words, human vs machine, per domain (corpus)
  rev_natural_dist        distribution of naturalness ratings per source (naturalness_ratings.csv)
  rev_natural_raters      mean rating of each rater per source (naturalness_ratings.csv)
  rev_tradeoff_auroc      cost vs robustness: latency (cost_measurements.json) against AUROC on
  rev_tradeoff_tpr        romanized text and TPR at 1% FPR (encoders_v2_summary.csv,
                          zeroshot_scriptmatched.csv, sard_v2.csv; protocol romanized_rule)

Every number in these figures can be recomputed from load_corpus() and
results/v2/naturalness_ratings.csv.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import figstyle as fs
from common import OUT, load_corpus

GEN = {"gptoss": "gpt-oss-120B", "mistral": "Mistral Small", "llama8b": "Llama-3.1-8B",
       "claude": "Claude Haiku 4.5", "gemini": "Gemini 2.5 Flash-Lite"}
SRC = {"B": "Organic Banglish\n(human)", "C": "Generated in\nBanglish", "D": "Code-mixing\nattack",
       "A": "Transliteration\nattack"}


def fig_corpus():
    c = load_corpus("t0")
    clean = c[c.attack == "clean"]
    doms, gens = list(fs.DOMAINS), list(GEN)
    m = clean[clean.label == 1]
    n = np.array([[((m.generator == g) & (m.domain == d)).sum() for d in doms] for g in gens])
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", fs.BLUE])
    cmap.set_bad("#f3f3f3")
    fig, ax = plt.subplots(figsize=(4.6, 2.5), constrained_layout=True)
    ax.imshow(np.ma.masked_equal(n, 0), cmap=cmap, vmin=0, vmax=n.max() * 1.15, aspect="auto")
    for i in range(n.shape[0]):
        for j in range(n.shape[1]):
            ax.text(j, i, str(n[i, j]) if n[i, j] else "–", ha="center", va="center", fontsize=7.5,
                    color="white" if n[i, j] > 0.6 * n.max() else fs.INK)
    ax.set_xticks(range(len(doms)), [f"{fs.DOMAINS[d]}\n({n[:, j].sum()})" for j, d in enumerate(doms)])
    ax.set_yticks(range(len(gens)), [f"{GEN[g]} ({n[i].sum()})" for i, g in enumerate(gens)])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fs.save(fig, "rev_corpus_generators")

    fig, ax = plt.subplots(figsize=(4.6, 2.5), constrained_layout=True)
    pos = np.arange(len(doms))
    for k, (lab, col, off) in enumerate([(0, fs.NEUTRAL, -0.19), (1, fs.BLUE, 0.19)]):
        data = [clean[(clean.domain == d) & (clean.label == lab)].n_words.values for d in doms]
        bp = ax.boxplot(data, positions=pos + off, widths=0.32, patch_artist=True, showfliers=False,
                        medianprops=dict(color=fs.INK, linewidth=1.2),
                        whiskerprops=dict(color=fs.INK2), capprops=dict(color=fs.INK2))
        for b in bp["boxes"]:
            b.set(facecolor=col, edgecolor=fs.INK2, alpha=0.85)
    ax.set_yscale("log")
    ticks = [20, 50, 100, 200, 500]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel("Length (words, log scale)")
    ax.set_xticks(pos, [fs.DOMAINS[d] for d in doms])
    fs.style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=fs.NEUTRAL, label="Human"), Patch(facecolor=fs.BLUE, label="Machine")],
              loc="upper right", ncol=2)
    fs.save(fig, "rev_corpus_lengths")


def fig_naturalness():
    r = pd.read_csv(OUT / "naturalness_ratings.csv")
    order = ["B", "C", "D", "A"]
    shades = ["#d6e6f8", "#a9cbf0", "#6fa8e8", "#3f88dd", "#1d5fae"]  # 1 (light) .. 5 (dark)
    fig, ax = plt.subplots(figsize=(4.6, 2.3), constrained_layout=True)
    for i, s in enumerate(order):
        x = r[r.source == s].rating
        left = 0.0
        for k in range(1, 6):
            w = (x == k).mean() * 100
            ax.barh(i, w, left=left, color=shades[k - 1], edgecolor="white", linewidth=1, height=0.62)
            if w >= 6:
                ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if k >= 4 else fs.INK)
            left += w
    ax.set_yticks(range(len(order)), [SRC[s] for s in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of ratings (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=shades[k], label=str(k + 1)) for k in range(5)],
              title="Rating (1 = clearly unnatural, 5 = completely natural)", title_fontsize=7,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, handlelength=1.2)
    fs.style(ax, grid="x")
    fs.save(fig, "rev_natural_dist")

    fig, ax = plt.subplots(figsize=(4.6, 2.3), constrained_layout=True)
    rm = r.groupby(["source", "rater"]).rating.mean().unstack()
    mk = {"R1": "o", "R2": "s", "R3": "D"}
    for i, s in enumerate(order):
        vals = rm.loc[s]
        ax.plot([vals.min(), vals.max()], [i, i], color=fs.GRID, linewidth=3, zorder=1)
        for rt, v in vals.items():
            ax.scatter(v, i, marker=mk[rt], s=26, color=fs.INK2, zorder=2,
                       label=f"Rater {rt[1]}" if i == 0 else None)
        mean = r[r.source == s].rating.mean()
        ax.scatter(mean, i, marker="|", s=220, color=fs.BLUE, linewidths=2.2, zorder=3,
                   label="Mean of all ratings" if i == 0 else None)
    ax.set_yticks(range(len(order)), [SRC[s] for s in order])
    ax.invert_yaxis()
    ax.set_xlim(1, 5.05)
    ax.set_xlabel("Mean rating (1 to 5)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handletextpad=0.3)
    fs.style(ax, grid="x")
    fs.save(fig, "rev_natural_raters")


def tradeoff_points() -> list[dict]:
    """One row per detector: measured latency/memory and romanized (script-matched) results."""
    import json
    cost = json.loads((OUT / "cost_measurements.json").read_text())
    enc = pd.read_csv(OUT / "encoders_v2_summary.csv").query("protocol == 'romanized_rule'")
    enc = enc.set_index("model")
    zs = pd.read_csv(OUT / "zeroshot_scriptmatched.csv")
    zs = zs[(zs.backbone == "qwen7b") & (zs.protocol == "romanized_rule")].set_index("detector")
    sd = pd.read_csv(OUT / "sard_v2.csv").query("protocol == 'translit_romanized_rule'")
    sd = sd.set_index("detector")
    gb = lambda k: cost[k]["peak_allocated_gb"]  # noqa: E731
    # augmented encoders share the architecture of the baseline encoders: same measured cost
    return [
        dict(key="fastdetectgpt", label="Fast-DetectGPT", hw="GPU",
             ms=cost["qwen7b"]["zero_shot_scores"]["mean_ms"], mem=f"{gb('qwen7b'):.1f} GB",
             auroc=zs.loc["fastdetectgpt", "auroc"], tpr=zs.loc["fastdetectgpt", "tpr_at_tau"], aug=False),
        dict(key="xlmr", label="XLM-R", hw="GPU", ms=cost["xlmr"]["mean_ms"], mem=f"{gb('xlmr'):.2f} GB",
             auroc=enc.loc["xlmr", "auroc"], tpr=enc.loc["xlmr", "tpr_at_tau"], aug=False),
        dict(key="banglabert", label="BanglaBERT", hw="GPU", ms=cost["banglabert"]["mean_ms"],
             mem=f"{gb('banglabert'):.2f} GB", auroc=enc.loc["banglabert", "auroc"],
             tpr=enc.loc["banglabert", "tpr_at_tau"], aug=False),
        dict(key="xlmr", label="XLM-R + aug.", hw="GPU", ms=cost["xlmr"]["mean_ms"],
             mem=f"{gb('xlmr'):.2f} GB", auroc=enc.loc["xlmr_augind", "auroc"],
             tpr=enc.loc["xlmr_augind", "tpr_at_tau"], aug=True),
        dict(key="banglabert", label="BanglaBERT + aug.", hw="GPU", ms=cost["banglabert"]["mean_ms"],
             mem=f"{gb('banglabert'):.2f} GB", auroc=enc.loc["banglabert_augind", "auroc"],
             tpr=enc.loc["banglabert_augind", "tpr_at_tau"], aug=True),
        dict(key="sard_full", label="SARD-full", hw="GPU + CPU",
             ms=cost["sard_full_end_to_end"]["mean_ms"], mem="3 scoring LMs",
             auroc=sd.loc["SARD-full", "auroc"], tpr=sd.loc["SARD-full", "tpr_at_val1"], aug=False),
        dict(key="sard_lite", label="SARD-lite", hw="CPU", ms=cost["sard_lite_cpu"]["mean_ms"],
             mem="<10 MB", auroc=sd.loc["SARD-lite+extra", "auroc"],
             tpr=sd.loc["SARD-lite+extra", "tpr_at_val1"], aug=False),
    ]


# label positions in data coordinates (x: ms, y: panel units), joined to the point by a leader
_POS = {
    "auroc": {"XLM-R + aug.": (50, 1.004, "left"), "BanglaBERT + aug.": (50, 0.952, "left"),
              "SARD-lite": (1.3, 0.80, "left"), "XLM-R": (50, 0.858, "left"),
              "BanglaBERT": (50, 0.705, "left"), "Fast-DetectGPT": (35000, 0.618, "right"),
              "SARD-full": (35000, 0.858, "right")},
    "tpr": {"BanglaBERT + aug.": (50, 94, "left"), "XLM-R + aug.": (50, 69, "left"),
            "SARD-lite": (1.3, 41, "left"), "BanglaBERT": (50, 30, "left"),
            "XLM-R": (50, 16, "left"), "Fast-DetectGPT": (35000, 30, "right"),
            "SARD-full": (35000, 16, "right")},
}


def fig_tradeoff():
    pts = tradeoff_points()
    for col, ylab, scale, ylim, name in (
            ("auroc", "AUROC, romanized text", 1, (0.6, 1.02), "rev_tradeoff_auroc"),
            ("tpr", "TPR at 1% FPR, romanized text (%)", 100, (-4, 100), "rev_tradeoff_tpr")):
        fig, ax = plt.subplots(figsize=(3.35, 2.75), layout="constrained")
        fs.style(ax, grid="both")
        ax.axvspan(1, 15, color="#f4f4f4", zorder=0)
        ax.text(3.9, ylim[0] + 0.03 * (ylim[1] - ylim[0]), "CPU only", ha="center", fontsize=6,
                color=fs.INK2)
        for p in pts:
            y = p[col] * scale
            kw = dict(color=fs.COLOR[p["key"]], marker=fs.MARKER[p["key"]], s=42, zorder=4,
                      linewidths=1.3)
            if p["aug"]:
                ax.scatter(p["ms"], y, facecolors="white", edgecolors=fs.COLOR[p["key"]], **{
                    k: v for k, v in kw.items() if k != "color"})
            else:
                ax.scatter(p["ms"], y, edgecolors="white", **kw)
            tx, ty, ha = _POS[col][p["label"]]
            val = f"{y:.3f}" if col == "auroc" else f"{y:.1f}%"
            # round half up, as in Table 20 (8.45 ms -> 8.5 ms)
            from decimal import ROUND_HALF_UP, Decimal
            q = Decimal(str(p["ms"])).quantize(Decimal("0.1") if p["ms"] < 100 else Decimal("1"),
                                                rounding=ROUND_HALF_UP)
            ms = f"{q}" if p["ms"] < 100 else f"{int(q):,}"
            ax.annotate(f"{p['label']}\n{val}, {ms} ms", (p["ms"], y), xytext=(tx, ty),
                        ha=ha, va="center", fontsize=5.6, color=fs.INK, linespacing=1.1,
                        arrowprops=dict(arrowstyle="-", color=fs.INK2, lw=0.5, shrinkA=1.5,
                                        shrinkB=4))
        ax.set_xscale("log")
        ax.set_xlim(1, 40000)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Latency per document (ms, log scale)")
        ax.set_ylabel(ylab)
        fs.save(fig, name)


def main() -> None:
    fs.setup()
    fig_corpus()
    fig_naturalness()
    fig_tradeoff()


if __name__ == "__main__":
    main()
