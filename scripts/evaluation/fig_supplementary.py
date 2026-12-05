"""Supplementary figures of the revised manuscript (per-run and per-backbone detail).

Writes figures/supplementary/sup_*.pdf (folder set by BANGLAMGT_FIG):
  sup_training     validation AUROC during fine-tuning, every run
  sup_confusion    confusion matrices at the 1%-FPR threshold, summed over seeds
  sup_roc_seeds    ROC curves of every seed, encoders x protocols
  sup_roc_zs       zero-shot ROC curves for every scoring backbone
  sup_zs_heatmap   Fast-DetectGPT AUROC, backbone x protocol
  sup_enc_dist     encoder score distributions on romanized text, native vs augmented training
  sup_labse        LaBSE meaning-preservation audit
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import figstyle as fs
from common import OUT

plt = fs.plt
SUPDIR = fs.FIGDIR / "supplementary"
CONFIGS = [("xlmr", "XLM-R"), ("xlmr_aug", "XLM-R + aug. (attack's romanizer)"),
           ("xlmr_augind", "XLM-R + aug. (independent)"), ("banglabert", "BanglaBERT"),
           ("banglabert_aug", "BanglaBERT + aug. (attack's romanizer)"),
           ("banglabert_augind", "BanglaBERT + aug. (independent)")]
SEEDS = (42, 43, 44)
SEEDCOL = {42: fs.BLUE, 43: fs.ORANGE, 44: fs.AQUA}
BACKBONES = [("qwen7b", "Qwen2.5-7B"), ("bloom7b", "BLOOM-7B"), ("bloomz7b", "BLOOMZ-7B"),
             ("xglm", "XGLM-4.5B"), ("mgpt", "mGPT"), ("mistral7b", "Mistral-7B"),
             ("gpt2large", "GPT-2 Large")]


def sup_training():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), layout="constrained", sharey=True)
    for ax, (cfg, lab) in zip(axes.ravel(), CONFIGS, strict=True):
        fs.style(ax, grid="both")
        for s in SEEDS:
            h = json.loads((OUT / "encoders_v2" / f"{cfg}_s{s}" / "history.json").read_text())
            st = [r["step"] for r in h["history"]]
            va = [r["val_auroc"] for r in h["history"]]
            ax.plot(st, va, color=SEEDCOL[s], marker="o", markersize=3, label=f"seed {s}")
        ax.set_title(lab, fontsize=7.5, loc="left")
        ax.set_ylim(0.9, 1.001)
        ax.set_xlabel("Optimisation step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation AUROC")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3)
    fs.save(fig, "sup_training", SUPDIR)


def sup_confusion():
    protos = [("Clean native", "h_native", "m_native"), ("Romanized (rule)", "h_rule", "m_rom")]
    fig, axes = plt.subplots(2, 6, figsize=(7.4, 3.0), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#257de0"])
    for j, (cfg, lab) in enumerate(CONFIGS):
        cms = [np.zeros((2, 2), dtype=int) for _ in protos]
        for s in SEEDS:
            t, tau = fs.encoder_preds(f"{cfg}_s{s}")
            g = fs.encoder_groups(t)
            for k, (_, neg, pos) in enumerate(protos):
                hn = (g[neg].prob_ai > tau).values
                mp = (g[pos].prob_ai > tau).values
                cms[k] += np.array([[(~hn).sum(), hn.sum()], [(~mp).sum(), mp.sum()]])
        for k, (pname, _, _) in enumerate(protos):
            ax = axes[k, j]
            cm = cms[k]
            rn = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(rn, cmap=cmap, vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]}\n{rn[a, b]:.0%}", ha="center", va="center",
                            fontsize=5.5, color="white" if rn[a, b] > 0.6 else fs.INK)
            ax.set_xticks([0, 1], ["H", "M"], fontsize=6)
            ax.set_yticks([0, 1], ["H", "M"], fontsize=6)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if k == 0:
                ax.set_title(lab.replace(" + aug. ", "\n+ aug. "), fontsize=6)
            if j == 0:
                ax.set_ylabel(f"{pname}\ntrue", fontsize=6.5)
            if k == 1:
                ax.set_xlabel("predicted", fontsize=6)
    fs.save(fig, "sup_confusion", SUPDIR)


def sup_roc_seeds():
    protos = [("Clean native", "h_native", "m_native"),
              ("Romanized vs rule-romanized", "h_rule", "m_rom"),
              ("Romanized vs organic Banglish", "h_org", "m_rom"),
              ("Banglish-generated", "h_org", "m_banglish")]
    fig, axes = plt.subplots(6, 4, figsize=(7.2, 9.6), layout="constrained", sharex=True,
                             sharey=True)
    for i, (cfg, lab) in enumerate(CONFIGS):
        for s in SEEDS:
            t, _ = fs.encoder_preds(f"{cfg}_s{s}")
            g = fs.encoder_groups(t)
            for j, (_, neg, pos) in enumerate(protos):
                f, tp = fs.roc(g[neg].prob_ai.values, g[pos].prob_ai.values)
                a = fs.auroc(g[neg].prob_ai.values, g[pos].prob_ai.values)
                ax = axes[i, j]
                ax.plot(np.clip(f, 1e-3, 1), tp, color=SEEDCOL[s], linewidth=1.1,
                        label=f"seed {s} ({a:.3f})")
        for j, (pname, _, _) in enumerate(protos):
            ax = axes[i, j]
            fs.style(ax, grid="both")
            ax.plot([1e-3, 1], [1e-3, 1], color=fs.INK2, linewidth=0.6, linestyle=(0, (3, 3)))
            ax.axvline(0.01, color=fs.INK2, linewidth=0.6, linestyle=":")
            ax.set_xscale("log")
            ax.set_xlim(1e-3, 1)
            ax.legend(loc="lower right", fontsize=5)
            if i == 0:
                ax.set_title(pname, fontsize=7)
            if j == 0:
                ax.set_ylabel(lab.replace(" + aug. ", "\n+ aug. "), fontsize=6.5)
            if i == 5:
                ax.set_xlabel("FPR (log)", fontsize=7)
    fs.save(fig, "sup_roc_seeds", SUPDIR)


def sup_roc_zs():
    protos = [("Clean native", "h_native", "m_native"),
              ("Romanized vs rule-romanized", "h_rule", "m_rom")]
    fig, axes = plt.subplots(2, 7, figsize=(7.4, 2.9), layout="constrained", sharex=True,
                             sharey=True)
    for j, (bb, lab) in enumerate(BACKBONES):
        df, _ = fs.zeroshot_scores(bb)
        g = fs.zeroshot_groups(df)
        for i, (pname, neg, pos) in enumerate(protos):
            ax = axes[i, j]
            fs.style(ax, grid="both")
            ax.plot([0, 1], [0, 1], color=fs.INK2, linewidth=0.6, linestyle=(0, (3, 3)))
            for d in ("logppl", "logrank", "fastdetectgpt"):
                f, tp = fs.roc(g[neg][d].values, g[pos][d].values)
                ax.plot(f, tp, color=fs.COLOR[d], linewidth=1.0, label=fs.LABEL[d])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
            ax.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
            if i == 0:
                ax.set_title(lab, fontsize=6.5)
            if j == 0:
                ax.set_ylabel(pname.replace(" vs ", "\nvs "), fontsize=6.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3)
    fs.save(fig, "sup_roc_zs", SUPDIR)


def sup_zs_heatmap():
    z = pd.read_csv(OUT / "zeroshot_scriptmatched.csv")
    protos = [("clean_native", "Clean"), ("paraphrase", "Paraphr."), ("backtrans", "Back-tr."),
              ("codemix_legacy", "Code-mix"), ("legacy_native", "Translit.\n(mismatched)"),
              ("romanized_rule", "Translit.\n(rule)"), ("romanized_org", "Translit.\n(organic)"),
              ("mixed_pool", "Mixed\npool"), ("banglish_native", "Banglish-\ngen.")]
    cmap = LinearSegmentedColormap.from_list("div", [fs.ORANGE, "#efefef", fs.BLUE])
    cmap.set_bad("#f7f7f7")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), layout="constrained", sharey=True)
    for ax, d in zip(axes, ("logppl", "logrank", "fastdetectgpt"), strict=True):
        p = z[z.detector == d].set_index(["backbone", "protocol"]).auroc
        m = np.array([[p.get((bb, pr), np.nan) for pr, _ in protos] for bb, _ in BACKBONES])
        im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=5.3,
                            color="white" if abs(m[i, j] - 0.5) > 0.38 else fs.INK)
        ax.set_xticks(range(len(protos)), [p for _, p in protos], fontsize=5.3, rotation=90)
        ax.set_yticks(range(len(BACKBONES)), [b for _, b in BACKBONES], fontsize=6.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(fs.LABEL[d], fontsize=7.5)
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("AUROC")
    cb.outline.set_visible(False)
    fs.save(fig, "sup_zs_heatmap", SUPDIR)


def sup_enc_dist():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), layout="constrained", sharex=True)
    bins = np.linspace(0, 1, 41)
    for i, enc in enumerate(("xlmr", "banglabert")):
        for j, (suf, ttl) in enumerate((("", ", native training"),
                                         ("_augind", " + aug. (independent romanizer)"))):
            t, tau = fs.encoder_preds(f"{enc}{suf}_s42")
            g = fs.encoder_groups(t)
            ax = axes[i, j]
            fs.style(ax)
            for key, lab, colr, ls in (("h_rule", "human, rule-romanized", fs.BLUE, "--"),
                                       ("h_org", "human, organic Banglish", fs.BLUE, ":"),
                                       ("m_rom", "machine, romanized", fs.ORANGE, "--")):
                v = g[key].prob_ai.values
                ax.hist(v, bins=bins, density=True, histtype="step", color=colr, linestyle=ls,
                        linewidth=1.4, label=f"{lab} (n={len(v)})")
            ax.axvline(tau, color=fs.INK, linewidth=0.9, label="threshold at 1% FPR")
            ax.set_yscale("log")
            ax.set_title(f"{fs.LABEL[enc]}{ttl} (seed 42)", fontsize=7.5, loc="left")
            if i == 1:
                ax.set_xlabel("Predicted probability machine-written")
            if j == 0:
                ax.set_ylabel("Density (log)")
            ax.legend(loc="upper center", fontsize=5.5)
    fs.save(fig, "sup_enc_dist", SUPDIR)


def sup_labse():
    d = pd.read_csv(OUT / "labse_validity_per_text.csv")
    d = d[d.attack != "translit"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    fs.style(a)
    bins = np.linspace(0.5, 1, 51)
    groups = [(("paraphrase", "machine"), "Paraphrasing", fs.BLUE),
              (("backtrans", "machine"), "Back-translation", fs.ORANGE),
              (("codemix", "machine"), "Code-mixing (machine)", fs.AQUA),
              (("codemix", "human_control"), "Code-mixing (human controls)", fs.VIOLET)]
    for (atk, src), lab, colr in groups:
        v = d[(d.attack == atk) & (d.source == src)].sim_doc.clip(lower=0.5)
        a.hist(v, bins=bins, density=True, histtype="step", color=colr, linewidth=1.4,
               label=f"{lab} (n={len(v)})")
    a.axvline(0.8, color=fs.INK, linewidth=0.9, label="validity threshold 0.80")
    a.set_xlabel("LaBSE cosine similarity to the source document")
    a.set_ylabel("Density")
    fs.title(a, "(a) Similarity distribution")
    a.legend(loc="upper left", fontsize=6)
    fs.style(b)
    ret = d.groupby(["attack", "domain"]).valid_doc.mean().unstack(0) * 100
    doms = [x for x in fs.DOMAINS if x in ret.index]
    xs = np.arange(len(doms))
    for k, (atk, lab, colr, mk) in enumerate((("paraphrase", "Paraphrasing", fs.BLUE, "o"),
                                              ("backtrans", "Back-translation", fs.ORANGE, "s"),
                                              ("codemix", "Code-mixing", fs.AQUA, "D"))):
        v = [ret.loc[dd, atk] if atk in ret.columns else np.nan for dd in doms]
        b.scatter(xs + (k - 1) * 0.18, v, s=34, color=colr, marker=mk, label=lab, zorder=3,
                  edgecolor="white", linewidth=0.8)
    b.set_xticks(xs, [fs.DOMAINS[x] for x in doms])
    b.set_ylim(90, 100.5)
    b.set_ylabel("Texts passing the audit (%)")
    fs.title(b, "(b) Retention by domain")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=6)
    fs.save(fig, "sup_labse", SUPDIR)


def main() -> None:
    fs.setup()
    for f in (sup_training, sup_confusion, sup_roc_seeds, sup_roc_zs, sup_zs_heatmap,
              sup_enc_dist, sup_labse):
        f()


if __name__ == "__main__":
    main()
