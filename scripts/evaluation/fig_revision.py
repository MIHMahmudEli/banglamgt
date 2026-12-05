"""Main-text figures of the revised manuscript (all from split_v2 results).

Inputs: results/v2/*.csv, encoder predictions, SARD per-text scores (sard_scores_v2.py)
the cached zero-shot scores and human_study/per_annotator_results.csv. Writes figures/rev_*.pdf (folder set by BANGLAMGT_FIG; + .png previews).

  rev_scriptshift   script-mismatched vs script-matched transliteration AUROC, all detectors
  rev_roc           ROC curves (log FPR) on clean native-script and romanized text
  rev_tpr           TPR at 1% FPR, detectors x conditions
  rev_zs_attacks    zero-shot AUROC under every attack and protocol
  rev_gen_domain    Fast-DetectGPT AUROC per generator and domain
  rev_augment       romanization-augmented fine-tuning
  rev_sard_dist     SARD score distributions (threshold shift under romanization)
  rev_ablation      SARD feature-group ablation
  rev_length        AUROC by length band; length-matched pairs
  rev_adaptive      adaptive stylometric attack
  rev_general       leave-one-generator-out and cross-domain transfer
  rev_human_roc     annotators in ROC space against detector ROC curves
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import figstyle as fs
from common import OUT

plt = fs.plt


# ------------------------------------------------------------------ 1. script shift
def fig_scriptshift():
    zs = pd.read_csv(OUT / "zeroshot_scriptmatched.csv").query("backbone == 'qwen7b'")
    zs = zs.set_index(["detector", "protocol"]).auroc
    enc = pd.read_csv(OUT / "encoders_v2_summary.csv").set_index(["model", "protocol"]).auroc
    sd = pd.read_csv(OUT / "sard_v2.csv").set_index(["detector", "protocol"]).auroc
    rows = [(fs.LABEL[d], zs[(d, "legacy_native")], zs[(d, "romanized_rule")],
             zs[(d, "romanized_org")]) for d in ("logppl", "logrank", "fastdetectgpt")]
    rows += [(fs.LABEL[m], enc[(m, "legacy_native")], enc[(m, "romanized_rule")],
              enc[(m, "romanized_org")]) for m in ("xlmr", "banglabert")]
    rows += [(lab, sd[(d, "translit_vs_native_human")], sd[(d, "translit_romanized_rule")],
              sd[(d, "translit_romanized_org")])
             for lab, d in (("SARD-full", "SARD-full"), ("SARD-lite", "SARD-lite+extra"))]
    fig, ax = plt.subplots(figsize=(6.8, 3.2), layout="constrained")
    fs.style(ax, grid="x")
    ax.axvline(0.5, color=fs.INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, mis, rule, org) in zip(y, rows, strict=True):
        lo, hi = min(mis, rule, org), max(mis, rule, org)
        ax.plot([lo, hi], [yi, yi], color=fs.GRID, linewidth=3, zorder=1, solid_capstyle="round")
        ax.scatter(mis, yi, s=46, facecolor="white", edgecolor=fs.INK2, linewidth=1.4, zorder=3)
        ax.scatter(rule, yi, s=46, color=fs.BLUE, marker="o", zorder=4, edgecolor="white",
                   linewidth=1.2)
        ax.scatter(org, yi, s=50, color=fs.ORANGE, marker="s", zorder=4, edgecolor="white",
                   linewidth=1.2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("AUROC, romanized machine text against human text")
    ax.axhline(3.5, color=fs.GRID, linewidth=0.8)
    ax.axhline(1.5, color=fs.GRID, linewidth=0.8)
    for yy, t in ((5.0, "Zero-shot\n(Qwen2.5-7B)"), (2.5, "Encoders\n(native training)"),
                  (0.5, "SARD")):
        ax.text(1.04, yy, t, transform=ax.get_yaxis_transform(), fontsize=7, color=fs.INK2,
                va="center")
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                      markeredgecolor=fs.INK2, label="vs native-script humans (mismatched)"),
               Line2D([], [], marker="o", linestyle="", color=fs.BLUE,
                      label="vs rule-romanized humans (matched)"),
               Line2D([], [], marker="s", linestyle="", color=fs.ORANGE,
                      label="vs organic Banglish humans (matched)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.5)
    fs.save(fig, "rev_scriptshift")


# ------------------------------------------------------------------ 2. ROC curves
def fig_roc():
    zdf, ztau = fs.zeroshot_scores("qwen7b")
    zg = fs.zeroshot_groups(zdf)
    sdf, staus = fs.sard_scores()
    sg = fs.sard_groups(sdf, "sard_lite_extra")
    curves = [("Fast-DetectGPT (zero-shot)", fs.BLUE, "-", zg, "fastdetectgpt")]
    enc = {}
    for run in ("xlmr_s42", "banglabert_s42", "xlmr_augind_s42", "banglabert_augind_s42"):
        t, _ = fs.encoder_preds(run)
        enc[run] = fs.encoder_groups(t)
    curves += [("XLM-R", fs.ORANGE, "-", enc["xlmr_s42"], "prob_ai"),
               ("BanglaBERT", fs.AQUA, "-", enc["banglabert_s42"], "prob_ai"),
               ("XLM-R + aug. (indep.)", fs.ORANGE, "--", enc["xlmr_augind_s42"], "prob_ai"),
               ("BanglaBERT + aug. (indep.)", fs.AQUA, "--", enc["banglabert_augind_s42"],
                "prob_ai"),
               ("SARD-lite", fs.YELLOW, "-", sg, "sard_lite_extra")]
    panels = [("(a) Clean, native script", "h_native", "m_native"),
              ("(b) Romanized vs\nrule-romanized humans", "h_rule", "m_rom"),
              ("(c) Romanized vs\norganic Banglish humans", "h_org", "m_rom")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), layout="constrained", sharey=True)
    for ax, (ttl, neg, pos) in zip(axes, panels, strict=True):
        fs.style(ax, grid="both")
        ax.plot([1e-3, 1], [1e-3, 1], color=fs.INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.axvline(0.01, color=fs.INK2, linewidth=0.7, linestyle=":")
        for lab, col, ls, g, sc in curves:
            fpr, tpr = fs.roc(g[neg][sc].values, g[pos][sc].values)
            fpr = np.clip(fpr, 1e-3, 1)
            a = fs.auroc(g[neg][sc].values, g[pos][sc].values)
            ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.5, label=lab)
            del a
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False-positive rate (log)")
        fs.title(ax, ttl)
    axes[0].set_ylabel("True-positive rate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, handlelength=2.6)
    fs.save(fig, "rev_roc")


# ------------------------------------------------------------------ 3. TPR heatmap
def fig_tpr():
    zs = pd.read_csv(OUT / "zeroshot_scriptmatched.csv").query("backbone == 'qwen7b'")
    zs = zs.set_index(["detector", "protocol"]).tpr_at_tau
    enc = pd.read_csv(OUT / "encoders_v2_summary.csv").set_index(["model", "protocol"]).tpr_at_tau
    sd = pd.read_csv(OUT / "sard_v2.csv").set_index(["detector", "protocol"]).tpr_at_val1
    cols = ["Clean", "Paraphrase", "Back-transl.", "Code-mix", "Romanized"]
    zp = ["clean_native", "paraphrase", "backtrans", "codemix_legacy", "romanized_rule"]
    ep = ["clean_native", "paraphrase", "backtrans", "codemix", "romanized_rule"]
    spp = ["clean_native", "paraphrase_vs_native_human", "backtrans_vs_native_human",
           "codemix_vs_native_human", "translit_romanized_rule"]
    rows, labels = [], []
    for d in ("logppl", "logrank", "fastdetectgpt"):
        rows.append([zs.get((d, p), np.nan) for p in zp])
        labels.append(fs.LABEL[d])
    for m, lab in (("xlmr", "XLM-R"), ("banglabert", "BanglaBERT"),
                   ("xlmr_augind", "XLM-R + aug."), ("banglabert_augind", "BanglaBERT + aug.")):
        rows.append([enc.get((m, p), np.nan) for p in ep])
        labels.append(lab)
    for d, lab in (("SARD-full", "SARD-full"), ("SARD-lite+extra", "SARD-lite")):
        rows.append([sd.get((d, p), np.nan) for p in spp])
        labels.append(lab)
    m = np.array(rows, dtype=float) * 100
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])
    cmap.set_bad("#f2f2f2")
    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            txt = "n/a" if np.isnan(v) else f"{v:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if (not np.isnan(v) and v > 60) else fs.INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for yy in (2.5, 6.5):
        ax.axhline(yy, color="white", linewidth=2.5)
    ax.xaxis.tick_top()
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("TPR at 1% FPR (%)")
    cb.outline.set_visible(False)
    fs.save(fig, "rev_tpr")


# ------------------------------------------------------------------ 4. zero-shot attacks
def fig_zs_attacks():
    zs = pd.read_csv(OUT / "zeroshot_scriptmatched.csv").query("backbone == 'qwen7b'")
    zs = zs.set_index(["detector", "protocol"]).auroc
    conds = [("clean_native", "Clean"), ("paraphrase", "Paraphrasing"),
             ("backtrans", "Back-translation"), ("codemix_legacy", "Code-mixing (native humans)"),
             ("codemix_rule", "Code-mixing (code-mixed humans)"),
             ("legacy_native", "Transliteration (native humans)*"),
             ("romanized_rule", "Transliteration (rule-romanized humans)"),
             ("romanized_org", "Transliteration (organic Banglish)"),
             ("mixed_pool", "Mixed pool (all humans)")]
    fig, ax = plt.subplots(figsize=(6.2, 3.1), constrained_layout=True)
    fs.style(ax, grid="x")
    ax.axvline(0.5, color=fs.INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    y = np.arange(len(conds))[::-1]
    for k, d in enumerate(("logppl", "logrank", "fastdetectgpt")):
        v = [zs[(d, p)] for p, _ in conds]
        ax.scatter(v, y + (k - 1) * 0.18, s=30, color=fs.COLOR[d], marker=fs.MARKER[d],
                   label=fs.LABEL[d], zorder=3, edgecolor="white", linewidth=0.8)
    ax.axhspan(y[5] - 0.45, y[5] + 0.45, color="#f5f5f5", zorder=0)
    ax.set_yticks(y, [c for _, c in conds])
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("AUROC (Qwen2.5-7B scorer)")
    ax.legend(loc="upper left")
    ax.text(0.99, -0.2, "*script-mismatched diagnostic", transform=ax.transAxes, ha="right",
            fontsize=6.5, color=fs.INK2)
    fs.save(fig, "rev_zs_attacks")


# ------------------------------------------------------------------ 5. generator x domain
def fig_gen_domain():
    df, _ = fs.zeroshot_scores("qwen7b")
    c = df[df.split == "clean"]
    gens = list(fs.GENERATORS)
    doms = list(fs.DOMAINS)
    m = np.full((len(gens), len(doms)), np.nan)
    n = np.zeros_like(m, dtype=int)
    for i, g in enumerate(gens):
        for j, d in enumerate(doms):
            pos = c[(c.label == 1) & (c.generator == g) & (c.domain == d)].fastdetectgpt
            neg = c[(c.label == 0) & (c.domain == d)].fastdetectgpt
            if len(pos) >= 10:
                m[i, j], n[i, j] = fs.auroc(neg.values, pos.values), len(pos)
    cmap = LinearSegmentedColormap.from_list("div", [fs.ORANGE, "#efefef", fs.BLUE])
    cmap.set_bad("#f7f7f7")
    fig, ax = plt.subplots(figsize=(5.0, 2.4), constrained_layout=True)
    im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isnan(m[i, j]):
                ax.text(j, i, "no texts", ha="center", va="center", fontsize=6.5, color=fs.INK2)
            else:
                ax.text(j, i, f"{m[i, j]:.2f}\n(n={n[i, j]})", ha="center", va="center",
                        fontsize=6.5, color="white" if abs(m[i, j] - 0.5) > 0.38 else fs.INK)
    ax.set_xticks(range(len(doms)), [fs.DOMAINS[d] for d in doms])
    ax.set_yticks(range(len(gens)), [fs.GENERATORS[g] for g in gens])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02, ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.set_label("Fast-DetectGPT AUROC")
    cb.outline.set_visible(False)
    fs.save(fig, "rev_gen_domain")


# ------------------------------------------------------------------ 6. augmentation
def fig_augment():
    e = pd.read_csv(OUT / "encoders_v2_summary.csv").set_index(["model", "protocol"])
    pr = pd.read_csv(OUT / "encoders_v2_per_run.csv")
    conds = [("", "Native training", fs.NEUTRAL), ("_aug", "+ aug. (attack's romanizer)",
                                                    "#9dc8f7"),
             ("_augind", "+ aug. (independent romanizer)", fs.BLUE)]
    panels = [("(a) AUROC vs\nrule-romanized humans", "romanized_rule", "auroc", "auroc_sd"),
              ("(b) AUROC vs\norganic Banglish", "romanized_org", "auroc", "auroc_sd"),
              ("(c) TPR at 1% FPR,\nromanized machine", "romanized_rule", "tpr_at_tau", None),
              ("(d) FPR, rule-\nromanized humans", "human FPR [romanized_rule]", "fpr_at_tau",
               None)]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9), layout="constrained")
    for ax, (ttl, proto, col, sdcol) in zip(axes, panels, strict=True):
        fs.style(ax)
        for k, (suf, lab, colr) in enumerate(conds):
            for i, enc in enumerate(("xlmr", "banglabert")):
                model = enc + suf
                v = e.loc[(model, proto), col]
                if sdcol:
                    err = e.loc[(model, proto), sdcol]
                else:
                    r = pr[(pr.model == model) & (pr.protocol == proto)][col]
                    err = r.std(ddof=1) if len(r) > 1 else 0
                scale = 100 if col != "auroc" else 1
                ax.bar(i + (k - 1) * 0.27, v * scale, width=0.25, color=colr,
                       yerr=err * scale, error_kw={"elinewidth": 0.8, "ecolor": fs.INK2,
                                                   "capsize": 1.5},
                       label=lab if i == 0 else None, zorder=3)
        ax.set_xticks([0, 1], ["XLM-R", "BanglaBERT"])
        fs.title(ax, ttl)
        if col == "auroc":
            ax.set_ylim(0, 1.05)
            ax.axhline(0.5, color=fs.INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        elif col == "tpr_at_tau":
            ax.set_ylim(0, 105)
            ax.set_ylabel("%")
        else:
            ax.set_ylim(0, 5)
            ax.set_ylabel("%")
            ax.axhline(1, color=fs.INK2, linewidth=0.7, linestyle=":")
    axes[0].set_ylabel("AUROC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3)
    fs.save(fig, "rev_augment")


# ------------------------------------------------------------------ panel figures (subfloats)
# Each function below writes one file per panel without an "(a)" title: the panels are
# assembled in LaTeX with \subfloat, whose subcaptions carry the panel letters.
HALF = (3.4, 2.35)


THIRD = (2.25, 3.0)  # one third of the full page width, drawn at print size


def _one(figsize=HALF):
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    return fig, ax


def fig_zs_domain():
    zdf, _ = fs.zeroshot_scores("qwen7b")
    c = zdf[zdf.split == "clean"]
    doms = ["wiki", "news", "qa_blog", "social_short", "banglish"]
    fig, ax = _one()
    fs.style(ax, chance=True)
    xs = np.arange(len(doms))
    for k, d in enumerate(("logppl", "logrank", "fastdetectgpt")):
        v = [fs.auroc(c[(c.domain == dm) & (c.label == 0)][d].values,
                      c[(c.domain == dm) & (c.label == 1)][d].values) for dm in doms]
        ax.bar(xs + (k - 1) * 0.27, v, width=0.25, color=fs.COLOR[d], label=fs.LABEL[d],
               zorder=3)
    ax.set_xticks(xs, [fs.DOMAINS[d] for d in doms])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("AUROC, clean text")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=6.3)
    fs.save(fig, "rev_zs_domain")


def fig_sard_dist():
    t, taus = fs.sard_scores()
    for col, name in (("sard_full", "rev_sard_dist_full"), ("sard_lite_extra", "rev_sard_dist_lite")):
        g = fs.sard_groups(t, col)
        fig, ax = _one(THIRD)  # printed three in a row (Figure 12)
        fs.style(ax)
        bins = np.linspace(0, 1, 41)
        for key, lab, colr, ls in (("h_native", "human, native", fs.BLUE, "-"),
                                   ("m_native", "machine, native", fs.ORANGE, "-"),
                                   ("h_rule", "human, romanized", fs.BLUE, "--"),
                                   ("m_rom", "machine, romanized", fs.ORANGE, "--")):
            v = g[key][col].values
            ax.hist(v, bins=bins, density=True, histtype="step", color=colr, linestyle=ls,
                    linewidth=1.1, label=f"{lab} ({len(v)})")
        ax.axvline(taus[col], color=fs.INK, linewidth=0.9, label="threshold (1% FPR)")
        ax.set_yscale("log")
        ax.set_xlabel("Score (probability machine)")
        ax.set_ylabel("Density (log)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=1, fontsize=5.6,
                  handlelength=1.6, handletextpad=0.4)
        fs.save(fig, name)


def fig_ablation():
    x = pd.read_csv(OUT / "sard_v2_extra.csv").query("analysis == 'ablation'")
    x = x.set_index(["config", "protocol"]).auroc
    cfgs = ["SARD-full (F1-F4)", "SARD-lite (F2+F4)", "without F1", "without F2", "without F3",
            "without F4", "F1 only", "F2 only", "F3 only", "F4 only"]
    fig, ax = _one(THIRD)  # printed three in a row (Figure 12)
    fs.style(ax, grid="x")
    ax.axvline(0.5, color=fs.INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    y = np.arange(len(cfgs))[::-1]
    for k, (proto, lab, colr) in enumerate((("clean_native", "Clean native", fs.BLUE),
                                            ("translit_romanized_rule",
                                             "Romanized (matched)", fs.ORANGE))):
        v = [x[(c, proto)] for c in cfgs]
        ax.barh(y + (0.5 - k) * 0.36, v, height=0.34, color=colr, label=lab, zorder=3)
        for yi, vi in zip(y, v, strict=True):
            ax.text(vi + 0.01, yi + (0.5 - k) * 0.36, f"{vi:.2f}", va="center", fontsize=5.2,
                    color=fs.INK)
    ax.set_yticks(y, [c.replace("-", "–") if "F1-F4" in c else c for c in cfgs])
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("AUROC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=1, fontsize=5.6, handlelength=1.6)
    fs.save(fig, "rev_ablation")


def fig_length():
    bands = [(0, 100), (100, 200), (200, 300), (300, 10_000)]
    blabel = ["<100", "100–200", "200–300", ">300"]

    def band_auc(neg, pos, col):
        out = []
        for lo, hi in bands:
            a = neg[(neg.n_words >= lo) & (neg.n_words < hi)][col].values
            b = pos[(pos.n_words >= lo) & (pos.n_words < hi)][col].values
            out.append(fs.auroc(a, b) if len(a) >= 10 and len(b) >= 10 else np.nan)
        return out

    series = []
    zdf, _ = fs.zeroshot_scores("qwen7b")
    zg = fs.zeroshot_groups(zdf)
    series.append(("Fast-DetectGPT", "fastdetectgpt",
                   band_auc(pd.concat([zg["h_native"], zg["h_org"]]),
                            pd.concat([zg["m_native"], zg["m_banglish"]]), "fastdetectgpt")))
    for enc in ("banglabert", "xlmr"):  # XLM-R drawn last (open markers) so it is not hidden
        vals = []
        for s in (42, 43, 44):
            t, _ = fs.encoder_preds(f"{enc}_s{s}")
            g = fs.encoder_groups(t)
            vals.append(band_auc(pd.concat([g["h_native"], g["h_org"]]),
                                 pd.concat([g["m_native"], g["m_banglish"]]), "prob_ai"))
        series.append((fs.LABEL[enc], enc, list(np.nanmean(np.array(vals), axis=0))))
    sd = pd.read_csv(OUT / "sard_v2.csv").set_index(["detector", "protocol"]).auroc
    series.append(("SARD-lite", "sard_lite",
                   [sd[("SARD-lite+extra", f"clean_len_{lo}-{hi}")] for lo, hi in bands]))

    fig, a = _one()
    fs.style(a, chance=True)
    for lab, key, v in series:
        if key == "xlmr":  # lies on BanglaBERT (both >= 0.998): dashed line, open markers on top
            a.plot(range(4), v, color=fs.COLOR[key], marker=fs.MARKER[key], markersize=5.5,
                   markerfacecolor="white", markeredgewidth=1.3, linestyle=(0, (3, 2)),
                   linewidth=1.3, label=lab, zorder=5)
        else:
            a.plot(range(4), v, color=fs.COLOR[key], marker=fs.MARKER[key], markersize=5,
                   markeredgecolor="white", label=lab)
    enc_v = {key: v for _, key, v in series}
    def rng(v):
        lo, hi = f"{min(v):.3f}", f"{max(v):.3f}"
        return lo if lo == hi else f"{lo}\u2013{hi}"
    a.text(1.5, 0.39, f"Encoders: XLM-R {rng(enc_v['xlmr'])}, BanglaBERT {rng(enc_v['banglabert'])}",
           ha="center", va="center", fontsize=6.3, color=fs.INK2)
    a.set_xticks(range(4), blabel)
    a.set_xlabel("Text length (words)")
    a.set_ylabel("AUROC, clean text")
    a.set_ylim(0.3, 1.02)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=5.8,
             handlelength=1.6, columnspacing=0.8)
    fs.save(fig, "rev_length_bands")

    fig, b = _one()
    fs.style(b, chance=True)
    doms = ["wiki", "news", "qa_blog", "social_short", "banglish"]
    sard = pd.read_csv(OUT / "sard_v2.csv")
    s = sard[sard.detector == "SARD-lite+extra"].set_index("protocol").auroc
    mt = sard[sard.detector == "SARD-lite (length-matched training)"].set_index("protocol").auroc
    mp = [s[f"clean_length_matched_pairs_{d}"] for d in doms]
    tr = [mt.get(f"clean_length_matched_pairs_{d}", np.nan) for d in doms]
    xs = np.arange(len(doms))
    b.bar(xs - 0.2, mp, width=0.38, color=fs.YELLOW, label="trained on full texts", zorder=3)
    b.bar(xs + 0.2, tr, width=0.38, color="#c98a00", label="trained on matched pairs", zorder=3)
    b.axhline(s["clean"], color=fs.INK, linewidth=0.8, linestyle=":")
    b.text(4.6, s["clean"] + 0.012, f"full-length texts {s['clean']:.3f}", ha="right",
           fontsize=6.3)
    b.set_xticks(xs, [fs.DOMAINS[d] for d in doms], fontsize=6.8)
    b.set_ylim(0.3, 1.02)
    b.set_ylabel("AUROC, matched pairs")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=6.3)
    fs.save(fig, "rev_length_pairs")


def fig_adaptive():
    d = pd.read_csv(OUT / "adaptive_v2.csv")
    for col, ylab, scale, name in (("auroc", "AUROC (95% CI)", 1, "rev_adaptive_auroc"),
                                   ("tpr_at_val1", "TPR at 1% FPR (%)", 100, "rev_adaptive_tpr")):
        fig, ax = _one()
        fs.style(ax)
        for proto, lab, colr, mk in (("clean_native", "Clean native", fs.BLUE, "o"),
                                     ("translit_romanized_rule", "Romanized (matched)",
                                      fs.ORANGE, "s")):
            r = d[d.protocol == proto].set_index("condition")
            v = [r.loc["unmodified", col] * scale, r.loc["adaptive", col] * scale]
            ax.plot([0, 1], v, color=colr, marker=mk, markersize=6, markeredgecolor="white",
                    label=lab)
            if col == "auroc":
                lo = [r.loc[c, "ci_lo"] for c in ("unmodified", "adaptive")]
                hi = [r.loc[c, "ci_hi"] for c in ("unmodified", "adaptive")]
                ax.vlines([0, 1], lo, hi, color=colr, linewidth=1)
            for xx, vv in zip((0, 1), v, strict=True):
                ax.annotate(f"{vv:.3f}" if scale == 1 else f"{vv:.1f}", (xx, vv),
                            xytext=(-8 if xx == 0 else 8, 0), textcoords="offset points",
                            ha="right" if xx == 0 else "left", va="center", fontsize=6.5)
        ax.set_xticks([0, 1], ["Unmodified", "Adaptive attack"])
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylabel(ylab)
        ax.set_ylim((0.85, 1.0) if scale == 1 else (0, 60))
        ax.legend(loc="lower left" if scale == 1 else "upper right", fontsize=6.3)
        fs.save(fig, name)


def fig_general():
    x = pd.read_csv(OUT / "sard_v2_extra.csv")
    lo = x[x.analysis == "leave_one_generator_out"]
    gens = ["gptoss", "mistral", "llama8b", "claude"]
    cd = x[x.analysis == "cross_domain"]
    doms = ["news", "wiki", "qa_blog", "social_short", "banglish"]
    for sub, keys, proto, names, name in (
            (lo, gens, "logo_{}", [fs.GENERATORS[g].replace(" ", "\n", 1) for g in gens],
             "rev_general_logo"),
            (cd, doms, "news_to_{}", [fs.DOMAINS[d] + ("\n(in)" if d == "news" else "")
                                      for d in doms], "rev_general_news")):
        fig, ax = _one()
        fs.style(ax, chance=True)
        xs = np.arange(len(keys))
        for k, (cfg, colr) in enumerate((("SARD-full", fs.MAGENTA), ("SARD-lite", fs.YELLOW))):
            v = [sub[(sub.config == cfg) & (sub.protocol == proto.format(kk))].auroc.iloc[0]
                 for kk in keys]
            ax.bar(xs + (k - 0.5) * 0.38, v, width=0.36, color=colr, label=cfg, zorder=3)
        ax.set_xticks(xs, names, fontsize=6.8)
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("AUROC")
        ax.legend(loc="upper right", ncol=2, fontsize=6.3)
        fs.save(fig, name)


# ------------------------------------------------------------------ 12. human ROC space
def fig_human_roc():
    from common import ROOT
    h = pd.read_csv(ROOT / "human_study" / "per_annotator_results.csv")
    zdf, _ = fs.zeroshot_scores("qwen7b")
    zg = fs.zeroshot_groups(zdf)
    t, _ = fs.sard_scores()
    sg = fs.sard_groups(t, "sard_lite_extra")
    fig, ax = plt.subplots(figsize=(3.6, 3.3), constrained_layout=True)
    fs.style(ax, grid="both")
    ax.plot([0, 1], [0, 1], color=fs.INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    neg = pd.concat([zg["h_native"], zg["h_org"]]).fastdetectgpt.values
    pos = pd.concat([zg["m_native"], zg["m_banglish"]]).fastdetectgpt.values
    f, tp = fs.roc(neg, pos)
    ax.plot(f, tp, color=fs.BLUE, label=f"Fast-DetectGPT ({fs.auroc(neg, pos):.2f})")
    neg = pd.concat([sg["h_native"], sg["h_org"]]).sard_lite_extra.values
    pos = pd.concat([sg["m_native"], sg["m_banglish"]]).sard_lite_extra.values
    f, tp = fs.roc(neg, pos)
    ax.plot(f, tp, color=fs.YELLOW, label=f"SARD-lite ({fs.auroc(neg, pos):.2f})")
    for _, m in h.iterrows():
        ax.scatter(m["human_fpr"], m["ai_recall"], s=40, color=fs.INK, zorder=4)
        ax.annotate(m["annotator"], (m["human_fpr"], m["ai_recall"]), xytext=(4, 3),
                    textcoords="offset points", fontsize=7)
    ax.scatter(h.human_fpr.mean(), h.ai_recall.mean(), s=55, facecolor="white",
               edgecolor=fs.INK, linewidth=1.4, zorder=4, label="annotator mean")
    ax.scatter([], [], s=40, color=fs.INK, label="annotators A–E")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right")
    fs.save(fig, "rev_human_roc")


def main() -> None:
    fs.setup()
    for f in (fig_scriptshift, fig_roc, fig_tpr, fig_zs_attacks, fig_zs_domain,
              fig_gen_domain, fig_augment,
              fig_sard_dist, fig_ablation, fig_length, fig_adaptive, fig_general,
              fig_human_roc):
        f()


if __name__ == "__main__":
    main()
