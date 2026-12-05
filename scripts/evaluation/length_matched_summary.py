"""Summarise the length-matched re-evaluation (CPU; run after length_matched_gpu.py).

Reads results/v2/length_matched/scores_*.parquet and writes length_matched_summary.csv:
AUROC with a bootstrap 95% CI for every detector on the 430 pairs, truncated ("matched") and at
full length ("full"), overall and per domain. Encoders are summarised per run and as mean +- sd
over seeds. Also writes length_matched_repro.csv: clean-test AUROC of each retrained encoder
next to the value reported in the paper (encoders_v2_per_run.csv).

usage: length_matched_summary.py [--import <folder with the downloaded LM*.zip files>]
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT, bootstrap_auroc, drop_excluded

# BANGLAMGT_LM_IN: read the scores from elsewhere (sensitivity analyses write to another OUT)
D = Path(os.environ.get("BANGLAMGT_LM_IN", OUT / "length_matched"))


def drop_excluded_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Drop every pair with an excluded text (BANGLAMGT_EXCLUDE), keeping pairs intact."""
    gone = set(df.sample_id) - set(drop_excluded(df).sample_id)
    return df[~df.pair_id.isin(set(df[df.sample_id.isin(gone)].pair_id))]
DOMAINS = ["wiki", "news", "qa_blog", "social_short", "banglish"]


def rows_for(df: pd.DataFrame, detector: str, col: str) -> list[dict]:
    out = []
    for v in ["full", "matched"]:
        d = df[df.version == v].dropna(subset=[col])
        for dom in ["all", *DOMAINS]:
            x = d if dom == "all" else d[d.domain == dom]
            auc, lo, hi = bootstrap_auroc(x.label.values, x[col].values)
            out.append(dict(detector=detector, version=v, domain=dom,
                            n_pairs=int(x.pair_id.nunique()), auroc=auc, ci_lo=lo, ci_hi=hi))
    return out


def import_zips(folder: str) -> None:
    """Unpack the Kaggle zips without touching the reported runs: pair scores go to
    length_matched/, retrained runs to length_matched_runs/<run>/ (never encoders_v2/)."""
    import zipfile
    from pathlib import Path

    for z in sorted(Path(folder).glob("LM*.zip")):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                parts = n.split("/")
                if parts[0] == "length_matched" and parts[-1].startswith("scores_"):
                    dest = D / parts[-1]
                elif parts[0] == "encoders_v2" and len(parts) == 3:
                    dest = OUT / "length_matched_runs" / parts[1] / parts[2]
                else:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(n))
        print("imported", z.name)


def main() -> None:
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "--import":
        import_zips(sys.argv[2])
    rows = []
    for f in sorted(D.glob("scores_*.parquet")):
        df = drop_excluded_pairs(pd.read_parquet(f))
        name = f.stem.removeprefix("scores_")
        if "prob_ai" in df:
            rows += rows_for(df, name, "prob_ai")
        else:
            for c in ["logppl", "logrank", "fastdetectgpt"]:
                rows += rows_for(df, f"{name}:{c}", c)
    res = pd.DataFrame(rows)
    # mean +- sd over seeds for the encoders
    enc = res[res.detector.str.match(r"^(xlmr|banglabert)(_aug)?_s\d+$")].copy()
    if len(enc):
        enc["family"] = enc.detector.str.replace(r"_s\d+$", "", regex=True)
        agg = (enc.groupby(["family", "version", "domain"])
               .agg(n_seeds=("auroc", "size"), auroc=("auroc", "mean"),
                    auroc_sd=("auroc", "std"), n_pairs=("n_pairs", "first")).reset_index()
               .rename(columns={"family": "detector"}))
        res = pd.concat([res, agg], ignore_index=True)
    res.to_csv(OUT / "length_matched_summary.csv", index=False)
    print(res[res.domain == "all"].to_string(index=False))

    # reproducibility of the retrained encoders
    hist = sorted((OUT / "length_matched_runs").glob("*/history.json"))
    if not hist:
        return
    ref = pd.read_csv(OUT / "encoders_v2_per_run.csv")
    ref = ref[ref.protocol == "clean_native"].set_index("run").auroc
    rep = []
    for h in hist:
        j = json.load(open(h))
        p = pd.read_parquet(h.parent / "predictions.parquet")
        te = p[(p.split == "test") & (p.attack == "clean") & (p.domain != "banglish")]
        from sklearn.metrics import roc_auc_score
        rep.append(dict(run=j["run"], reported=ref.get(j["run"], np.nan),
                        retrained=roc_auc_score(te.label, te.prob_ai)))
    if rep:
        rep = pd.DataFrame(rep)
        rep["diff"] = rep.retrained - rep.reported
        rep.to_csv(OUT / "length_matched_repro.csv", index=False)
        print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
