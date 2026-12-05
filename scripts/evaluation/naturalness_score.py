"""Score the native-speaker naturalness rating (Reviewer 1.9).

usage: naturalness_score.py --study <study folder> --returned <folder with returned workbooks>

1. Every returned workbook is fingerprinted (SHA-256) and an untouched copy is stored in
   <study>/private/received/ the first time it is seen (never overwritten); the log is
   <study>/private/received_manifest.csv. All numbers are computed from those copies.
2. Validation against the issued workbook of the same rater: same item codes in the same rows,
   identical texts, every naturalness rating an integer 1-5, every meaning answer Yes/No.
   A workbook that fails is reported and not scored.
3. Results (no texts) under BANGLAMGT_OUT (default results/v2):
   naturalness_ratings.csv   one row per item and rater (code, sample_id, source, rating, meaning)
   naturalness_summary.csv   per source: mean rating with item-bootstrap 95% CI, share rated
                             4-5, share meaning clear, per-rater means; differences to source B
   naturalness_agreement.csv Krippendorff's alpha (ordinal) over all items and per source
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT, SEED

SOURCES = {"A": "Transliteration attack", "B": "Organic Banglish (human)",
           "C": "Generated directly in Banglish", "D": "Code-mixing attack"}


def read_sheet(path: Path) -> pd.DataFrame:
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)["Ratings"]
    rows = [[c.value for c in r[:6]] for r in ws.iter_rows(min_row=2)]
    return pd.DataFrame(rows, columns=["no", "code", "text", "rating", "meaning", "comment"])


def alpha_ordinal(mat: np.ndarray) -> float:
    """Krippendorff's alpha, ordinal metric. mat: items x raters, NaN = missing."""
    vals = np.unique(mat[~np.isnan(mat)])
    idx = {v: i for i, v in enumerate(vals)}
    k = len(vals)
    o = np.zeros((k, k))
    for row in mat:
        r = row[~np.isnan(row)]
        m = len(r)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[idx[r[a]], idx[r[b]]] += 1 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    d = np.zeros((k, k))
    for c in range(k):
        for e in range(k):
            lo, hi = min(c, e), max(c, e)
            d[c, e] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    d_o = (o * d).sum()
    d_e = (np.outer(n_c, n_c) * d).sum() / (n - 1)
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def boot_mean(item_means: np.ndarray, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = [rng.choice(item_means, len(item_means)).mean() for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--returned", required=True)
    args = ap.parse_args()
    study, priv = Path(args.study), Path(args.study) / "private"
    key = pd.read_csv(priv / "key.csv")
    (priv / "received").mkdir(exist_ok=True)
    man_p = priv / "received_manifest.csv"
    man = pd.read_csv(man_p) if man_p.exists() else pd.DataFrame(
        columns=["file", "sha256", "first_seen"])

    ratings = []
    for f in sorted(Path(args.returned).glob("Naturalness_Rater_R*.xlsx")):
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        if h not in set(man.sha256):
            man.loc[len(man)] = [f.name, h, dt.datetime.now().isoformat(timespec="seconds")]
        kept = priv / "received" / f"{f.stem}_{h[:12]}.xlsx"
        if not kept.exists():
            kept.write_bytes(f.read_bytes())
        rater = f.stem.split("_")[-1]
        got, ref = read_sheet(kept), read_sheet(priv / "issued" / f.name)
        problems = []
        if list(got.code) != list(ref.code):
            problems.append("item codes or their order changed")
        if list(got.text) != list(ref.text):
            problems.append("texts changed")
        got["rating"] = got.rating.apply(lambda v: str(v).strip())  # drop-down may store text
        got["rating"] = got.rating.where(got.rating.isin(["1", "2", "3", "4", "5", "1.0", "2.0",
                                                          "3.0", "4.0", "5.0"]))
        bad_r = got[got.rating.isna()]
        bad_m = got[~got.meaning.astype(str).str.strip().str.lower().isin(["yes", "no"])]
        if len(bad_r):
            problems.append(f"{len(bad_r)} naturalness cells missing/invalid (rows {list(bad_r.no)[:10]})")
        if len(bad_m):
            problems.append(f"{len(bad_m)} meaning cells missing/invalid (rows {list(bad_m.no)[:10]})")
        print(f"{f.name}: sha256 {h[:16]}  " + ("OK" if not problems else "NOT SCORED: " + "; ".join(problems)))
        if problems:
            continue
        g = got.merge(key[["code", "source", "sample_id"]], on="code")
        g["rater"] = rater
        g["meaning_clear"] = g.meaning.str.strip().str.lower().eq("yes")
        ratings.append(g[["code", "sample_id", "source", "rater", "rating", "meaning_clear"]])
    man.to_csv(man_p, index=False)
    if not ratings:
        print("no valid workbooks yet")
        return
    r = pd.concat(ratings, ignore_index=True)
    r["rating"] = r.rating.astype(float).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    r.sort_values(["code", "rater"]).to_csv(OUT / "naturalness_ratings.csv", index=False)

    item = r.groupby(["source", "code"]).rating.mean()
    rows = []
    for s, name in SOURCES.items():
        x = r[r.source == s]
        im = item.loc[s].values
        lo, hi = boot_mean(im)
        row = dict(source=s, label=name, n_items=len(im), n_raters=x.rater.nunique(),
                   mean=im.mean(), ci_lo=lo, ci_hi=hi, share_4_5=(x.rating >= 4).mean(),
                   meaning_clear=x.meaning_clear.mean())
        row.update({f"mean_{k}": v for k, v in x.groupby("rater").rating.mean().items()})
        if s != "B":
            rng = np.random.default_rng(SEED)
            ib = item.loc["B"].values
            diffs = [rng.choice(im, len(im)).mean() - rng.choice(ib, len(ib)).mean()
                     for _ in range(2000)]
            row.update(diff_vs_B=im.mean() - ib.mean(), diff_lo=np.percentile(diffs, 2.5),
                       diff_hi=np.percentile(diffs, 97.5))
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "naturalness_summary.csv", index=False)
    wide = r.pivot_table(index="code", columns="rater", values="rating")
    src = key.set_index("code").source
    ag = [dict(scope="all", n_items=len(wide), alpha_ordinal=alpha_ordinal(wide.values.astype(float)))]
    for s in SOURCES:
        w = wide[wide.index.map(src) == s]
        ag.append(dict(scope=s, n_items=len(w), alpha_ordinal=alpha_ordinal(w.values.astype(float))))
    pd.DataFrame(ag).to_csv(OUT / "naturalness_agreement.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print(pd.DataFrame(ag).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
