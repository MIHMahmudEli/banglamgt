"""Sensitivity of the reported results to the 134 generator refusals (CPU).

134 of the 2,851 clean machine texts are English refusals or clarification requests (all
Claude Haiku 4.5, code-mixed Banglish domain: 95 train / 22 validation / 17 test) instead of
Banglish text. They are listed in results/v2/refusal_excluded_ids.csv (ids only; built
with --build-list). No attacked text descends from them.

Run the evaluations once more with the list excluded (common.BANGLAMGT_EXCLUDE), into
results/v2/sens_refusals/, then run this script to compare:

  R=results/v2
  export BANGLAMGT_EXCLUDE=$R/refusal_excluded_ids.csv BANGLAMGT_OUT=$R/sens_refusals
  BANGLAMGT_RUNS=$R/encoders_v2 python eval_encoders_v2.py
  python eval_zeroshot_scriptmatched.py; python eval_encoders_heldout.py
  python sard_v2.py; python sard_v2_extra.py            # SARD is retrained without them
  BANGLAMGT_LM_IN=$R/length_matched python length_matched_summary.py
  python refusal_sensitivity.py

The back-transliteration defence (backtranslit_baseline.py) needs a GPU; its Banglish-generated
column is recomputed here from the cached per-text scores (backtranslit_scores.parquet), which
reproduce the reported values exactly. The retrained encoders still include the 95 training
refusals (retraining needs a GPU).

Output: results/v2/sens_refusals/refusal_sensitivity.csv (reported vs excluded, per
detector and protocol, for every value that changes by more than 0.0005),
backtranslit_banglish_native.csv, and generator_fastdetectgpt.csv (Fast-DetectGPT AUROC per
generator, pooled and in the Banglish domain, with and without the refusals).
"""

from __future__ import annotations

import re
import sys

import pandas as pd

from common import OUT, load_corpus, load_split

REFUSAL = re.compile(r"I'd be happy|I can't|I cannot|I'm sorry|I am sorry|Could you (?:please )?"
                     r"(?:tell|specify|provide)|I notice (?:you|your)|As an AI|I'm not able|"
                     r"I don't have|your request", re.I)
EN = set("the a an and to of you your please which what product i would be happy help review "
         "specify provide could can notice it for with this that me know".split())
S = OUT / "sens_refusals"


def build_list() -> None:
    df = load_corpus("t0").merge(load_split()[["sample_id", "split"]], on="sample_id")
    m = df[(df.label == 1) & (df.attack == "clean")].copy()
    words = m.text.str.lower().str.findall(r"[a-z']+")
    m["en_share"] = words.map(lambda w: sum(x in EN for x in w) / max(len(w), 1))
    m["pattern"] = m.text.str.contains(REFUSAL)
    # the two signals must agree in the Latin-script Banglish domain: every pattern hit is mostly
    # English, no other Banglish machine text is (the pattern matches nothing outside it)
    bg = m[m.domain == "banglish"]
    assert m[m.pattern].domain.eq("banglish").all(), "pattern hits outside Banglish"
    assert bg[bg.pattern].en_share.min() > bg[~bg.pattern].en_share.max(), "signals disagree"
    print(f"English share: refusals >= {bg[bg.pattern].en_share.min():.2f}, "
          f"other Banglish machine texts <= {bg[~bg.pattern].en_share.max():.2f}")
    r = m[m.pattern][["sample_id", "domain", "generator", "split"]].sort_values("sample_id")
    assert not df.parent_id.isin(set(r.sample_id)).any(), "attacked descendants exist"
    r["reason"] = "generator refusal or clarification request in English (no Banglish text)"
    r.to_csv(OUT / "refusal_excluded_ids.csv", index=False)
    print(len(r), "refusals;", r.groupby("split").size().to_dict())


def compare(name: str, keys: list[str], label: str) -> pd.DataFrame:
    a, b = pd.read_csv(OUT / name), pd.read_csv(S / name)
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any(), f"{name}: keys not unique"
    m = a.merge(b, on=keys, suffixes=("_reported", "_excluded"))
    m["delta"] = m.auroc_excluded - m.auroc_reported
    m["source"] = label
    return m


def generator_auroc() -> None:
    """Fast-DetectGPT (Qwen2.5-7B) AUROC per generator on clean text, with and without refusals.

    As in the generator table and Figure (generator x domain): machine texts of one generator
    against all clean human texts (pooled) or the human texts of the same domain (Banglish).
    """
    import figstyle as fs

    ref = set(pd.read_csv(OUT / "refusal_excluded_ids.csv").sample_id)
    df, _ = fs.zeroshot_scores("qwen7b")
    c = df[df.split == "clean"]
    rows = []
    for scope in ("all domains", "banglish"):
        d = c if scope == "all domains" else c[c.domain == "banglish"]
        neg = d[d.label == 0].fastdetectgpt.values
        for g in sorted(d[d.label == 1].generator.unique()):
            pos = d[(d.label == 1) & (d.generator == g)]
            keep = pos[~pos.sample_id.isin(ref)]
            rows.append(dict(generator=g, scope=scope, n=len(pos),
                             auroc=fs.auroc(neg, pos.fastdetectgpt.values), n_excluded=len(keep),
                             auroc_excluded=fs.auroc(neg, keep.fastdetectgpt.values)
                             if len(keep) >= 10 else float("nan")))
    out = pd.DataFrame(rows)
    out.to_csv(S / "generator_fastdetectgpt.csv", index=False)
    print(out[out.generator == "claude"].round(3).to_string(index=False))


def main() -> None:
    if "--build-list" in sys.argv:
        build_list()
        return
    generator_auroc()
    parts = [
        compare("zeroshot_scriptmatched.csv", ["backbone", "detector", "protocol"], "zero-shot"),
        compare("encoders_v2_per_run.csv", ["run", "protocol"], "encoders_v2"),
        compare("encoders_heldout_per_run.csv", ["run", "attack", "protocol"], "encoders_submitted"),
        compare("sard_v2.csv", ["detector", "protocol"], "SARD"),
        compare("sard_v2_extra.csv", ["analysis", "config", "protocol"], "SARD extra"),
        compare("length_matched_summary.csv", ["detector", "version", "domain"], "length-matched"),
    ]
    bt = pd.read_csv(S / "backtranslit_banglish_native.csv")
    bt = bt.rename(columns={"auroc": "auroc_reported", "auroc_ex": "auroc_excluded"})
    bt["delta"] = bt.auroc_excluded - bt.auroc_reported
    bt["source"] = "back-transliteration"
    bt["protocol"] = "banglish_native"
    allr = pd.concat(parts + [bt], ignore_index=True)
    changed = allr[allr.delta.abs() > 0.0005]
    changed.to_csv(S / "refusal_sensitivity.csv", index=False)
    print(allr.groupby("source").delta.agg(lambda x: x.abs().max()).round(4).to_string())
    print(len(changed), "values change by more than 0.0005")


if __name__ == "__main__":
    main()
