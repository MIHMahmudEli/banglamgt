"""Shared figure style and data loaders for the revision figures.

One fixed colour per detector across every figure (validated categorical palette); augmented
encoders keep their encoder's colour with a dashed line. Text and axes use neutral inks.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, OUT, ROOT, load_split, threshold_at_fpr

INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
COLOR = {"fastdetectgpt": BLUE, "xlmr": ORANGE, "banglabert": AQUA, "sard_lite": YELLOW,
         "sard_full": MAGENTA, "logppl": GREEN, "logrank": VIOLET}
MARKER = {"fastdetectgpt": "o", "xlmr": "s", "banglabert": "D", "sard_lite": "^",
          "sard_full": "v", "logppl": "P", "logrank": "X"}
LABEL = {"fastdetectgpt": "Fast-DetectGPT", "logppl": "Log-perplexity", "logrank": "Log-rank",
         "xlmr": "XLM-R", "banglabert": "BanglaBERT", "sard_full": "SARD-full",
         "sard_lite": "SARD-lite"}
DOMAINS = {"wiki": "Wikipedia", "news": "News", "qa_blog": "Blog/QA",
           "social_short": "Social", "banglish": "Banglish"}
GENERATORS = {"gptoss": "gpt-oss-120B", "mistral": "Mistral Small", "llama8b": "Llama-3.1-8B",
              "claude": "Claude Haiku 4.5"}

FIGDIR = Path(os.environ.get("BANGLAMGT_FIG", ROOT / "figures"))


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "legend.frameon": False, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "pdf.fonttype": 42})


def style(ax, grid: str = "y", chance: bool = False) -> None:
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    if chance:
        ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)


def title(ax, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=9)


def save(fig, name: str, outdir: Path = FIGDIR) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf")
    if os.environ.get("FIG_PNG"):  # preview images only on request; the manuscript uses PDFs
        fig.savefig(outdir / f"{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", outdir / f"{name}.pdf")


# ---------------------------------------------------------------- per-text score loaders
def zeroshot_scores(bb: str = "qwen7b") -> tuple[pd.DataFrame, dict]:
    """Zero-shot scores (full core collection) and validation-calibrated thresholds.

    Uses the loader of eval_zeroshot_scriptmatched.py, so every figure plots exactly the scores
    behind the tables: the main score files plus the revision scores (1,024-token setting;
    rule-romanized val/test human documents relabelled to atk_translit)."""
    from eval_zeroshot_scriptmatched import load
    df = load(bb)
    sp = load_split()
    df = df.merge(sp[["sample_id", "n_words"]], on="sample_id", how="left")
    val_ids = set(sp.query("split == 'val'").sample_id)
    c = df[df.split == "clean"]
    h_val = c[(c.label == 0) & (c.domain != "banglish") & c.sample_id.isin(val_ids)]
    taus = {d: threshold_at_fpr(h_val[d].values, 0.01)
            for d in ("logppl", "logrank", "fastdetectgpt")}
    return df, taus


def zeroshot_groups(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    c = df[df.split == "clean"]
    tr = df[df.split == "atk_translit"]
    return {"h_native": c[(c.label == 0) & (c.domain != "banglish")],
            "h_org": c[(c.label == 0) & (c.domain == "banglish")],
            "m_native": c[(c.label == 1) & (c.domain != "banglish")],
            "m_banglish": c[(c.label == 1) & (c.domain == "banglish")],
            "h_rule": tr[tr.label == 0], "m_rom": tr[tr.label == 1]}


def encoder_preds(run: str) -> tuple[pd.DataFrame, float]:
    p = pd.read_parquet(OUT / "encoders_v2" / run / "predictions.parquet")
    hv = p[(p.split == "val") & (p.attack == "clean") & (p.label == 0) & (p.domain != "banglish")]
    return p[p.split == "test"], threshold_at_fpr(hv.prob_ai.values, 0.01)


def encoder_groups(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    c = t[t.attack == "clean"]
    return {"h_native": c[(c.label == 0) & (c.domain != "banglish")],
            "h_org": c[(c.label == 0) & (c.domain == "banglish")],
            "m_native": c[(c.label == 1) & (c.domain != "banglish")],
            "m_banglish": c[(c.label == 1) & (c.domain == "banglish")],
            "h_rule": t[t.attack.isin(["translit", "translit_synthetic_human"]) & (t.label == 0)],
            "m_rom": t[(t.attack == "translit") & (t.label == 1)]}


def sard_scores() -> tuple[pd.DataFrame, dict]:
    import json
    s = pd.read_parquet(OUT / "sard_v2_scores.parquet")
    taus = json.loads((OUT / "sard_v2_thresholds.json").read_text())
    return s[s.split == "test"], taus


def sard_groups(t: pd.DataFrame, col: str) -> dict[str, pd.DataFrame]:
    t = t[t[col].notna()]
    if col != "sard_lite_extra":
        t = t[t.tier == "core"]
    c = t[t.attack == "clean"]
    return {"h_native": c[(c.label == 0) & (c.domain != "banglish")],
            "h_org": c[(c.label == 0) & (c.domain == "banglish")],
            "m_native": c[(c.label == 1) & (c.domain != "banglish")],
            "m_banglish": c[(c.label == 1) & (c.domain == "banglish")],
            "h_rule": t[(t.attack == "translit") & (t.label == 0)],
            "m_rom": t[(t.attack == "translit") & (t.label == 1)]}


def roc(neg: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.metrics import roc_curve
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    ok = ~np.isnan(s)
    fpr, tpr, _ = roc_curve(y[ok], s[ok])
    return fpr, tpr


def auroc(neg, pos) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    s = np.r_[neg, pos]
    ok = ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok]))
