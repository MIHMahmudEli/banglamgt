"""Score the returned human-detectability sheets against the hidden key (human-floor study).

Supports N annotators (full overlap: every annotator labels every item). Reports, per
annotator and for the majority-vote / soft consensus: accuracy, AI-recall (TPR) and
human-FPR, and a confidence-signed AUROC (guess mapped to +/-confidence). Also reports the
across-annotator mean +/- SD accuracy (the human floor with a CI), per-domain consensus
AUROC, Fleiss' kappa across all raters, and mean pairwise raw agreement.

Usage:
  python scripts/score_human_eval.py                       # auto-globs annotation/filled_*.csv
  python scripts/score_human_eval.py --key annotation/key.csv --filled annotation/filled_*.csv
Writes annotation/human_eval_results.json and prints a summary.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

GUESS_COL = "your_guess (Human/AI)"
CONF_COL = "confidence (1-5)"


def _norm_guess(v: str) -> int:
    v = (v or "").strip().lower()
    if v in {"ai", "a", "1", "machine", "bot", "llm", "gpt"}:
        return 1
    if v in {"human", "h", "0", "person", "real"}:
        return 0
    raise ValueError(f"unparseable guess: {v!r} (use Human/AI)")


def _rows(path: str):
    """Yield dict rows from a filled sheet (.csv or .xlsx), keyed by header name."""
    if path.lower().endswith(".xlsx"):
        from openpyxl import load_workbook
        wb = load_workbook(path, data_only=True, read_only=True)
        ws = wb["Label"] if "Label" in wb.sheetnames else wb[wb.sheetnames[-1]]
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else "" for h in next(it)]
        for vals in it:
            yield {header[i]: vals[i] for i in range(min(len(header), len(vals)))}
    else:
        yield from csv.DictReader(open(path, encoding="utf-8-sig"))


def _read_sheet(path: str) -> dict[str, tuple[int, float]]:
    """display_id -> (guess 0/1, confidence 1-5). Handles the tick-grid workbook
    (Human/AI + 1..5 columns) and the older Human/AI + confidence dropdown format."""
    out: dict[str, tuple[int, float]] = {}
    rows = list(_rows(path))
    if not rows:
        return out
    cols = set(rows[0].keys())
    grid = {"Human", "AI", "1", "5"} <= cols  # tick-grid layout
    bad = 0
    for r in rows:
        did = str(r.get("display_id") or "").strip()
        if not did:
            continue
        if grid:
            hum = str(r.get("Human") or "").strip()
            ai = str(r.get("AI") or "").strip()
            if bool(hum) == bool(ai):  # 0 or 2 guess ticks -> unanswered/ambiguous
                bad += 1 if (hum or ai) else 0
                continue
            g = 1 if ai else 0
            ticks = [k for k in ("1", "2", "3", "4", "5") if str(r.get(k) or "").strip()]
            c = float(ticks[0]) if len(ticks) == 1 else (float(max(ticks)) if ticks else 3.0)
        else:
            raw_g = r.get(GUESS_COL)
            if raw_g is None or str(raw_g).strip() == "":
                continue
            g = _norm_guess(str(raw_g))
            try:
                c = float(str(r.get(CONF_COL) or "3").strip() or 3)
            except ValueError:
                c = 3.0
        out[did] = (g, min(max(c, 1.0), 5.0))
    if bad:
        print(f"  note: {Path(path).name} had {bad} row(s) with two guess ticks — skipped")
    return out


def _metrics(y: np.ndarray, guess: np.ndarray, signed: np.ndarray) -> dict:
    acc = float((guess == y).mean())
    ai, hum = y == 1, y == 0
    tpr = float(guess[ai].mean()) if ai.any() else float("nan")   # AI-recall
    fpr = float(guess[hum].mean()) if hum.any() else float("nan")  # human flagged AI
    auroc = float(roc_auc_score(y, signed)) if len(set(y.tolist())) == 2 else float("nan")
    return {"n": int(len(y)), "accuracy": acc, "ai_recall": tpr, "human_fpr": fpr,
            "auroc": auroc}


def _fleiss_kappa(votes: np.ndarray) -> float:
    """votes: (n_items, n_categories) counts per item. Binary here (n_categories=2)."""
    n_items, _ = votes.shape
    n_raters = votes[0].sum()
    p_j = votes.sum(axis=0) / (n_items * n_raters)          # category marginals
    P_i = (np.square(votes).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    P_bar = P_i.mean()
    P_e = float(np.square(p_j).sum())
    return float((P_bar - P_e) / (1 - P_e)) if (1 - P_e) > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="annotation/key.csv")
    ap.add_argument("--filled", nargs="*", default=None,
                    help="filled sheets; default globs annotation/filled_*.csv")
    args = ap.parse_args()

    # accept returned workbooks named filled_X.* OR annotator_X.xlsx (no rename needed);
    # top-level annotation/ only, so the blank templates in annotation/xlsx/ are not picked up
    paths = args.filled or sorted(
        glob.glob("annotation/filled_*.csv") + glob.glob("annotation/filled_*.xlsx")
        + glob.glob("annotation/annotator_*.xlsx"))
    if not paths:
        ap.error("no filled sheets found (annotation/filled_*.{csv,xlsx} or annotator_*.xlsx)")
    sheets = {}
    for p in paths:
        m = re.search(r"(?:filled|annotator)_([A-Za-z0-9]+)\.(?:csv|xlsx)$", Path(p).name)
        sheets[m.group(1) if m else Path(p).stem] = _read_sheet(p)
    names = sorted(sheets)
    print(f"loaded {len(names)} annotators: {', '.join(names)}")

    key = {r["display_id"]: r for r in csv.DictReader(open(args.key, encoding="utf-8-sig"))}
    ids = [d for d in key if all(d in s for s in sheets.values())]
    for a, s in sheets.items():
        miss = sorted(set(key) - set(s))
        if miss:
            print(f"warning: annotator {a} missing {len(miss)} labels (item(s) dropped): "
                  f"{miss[:5]}...")

    y = np.array([int(key[d]["true_label"]) for d in ids])
    dom = np.array([key[d]["domain"] for d in ids])
    guess = {a: np.array([sheets[a][d][0] for d in ids]) for a in names}
    signed = {a: np.array([(1 if sheets[a][d][0] else -1) * sheets[a][d][1] for d in ids])
              for a in names}

    out: dict = {"n_items": len(ids), "n_annotators": len(names),
                 "annotators": {}, "consensus": {}, "per_domain": {}, "agreement": {}}

    # ---- per-annotator ----
    print(f"\n=== Human-detectability floor (n={len(ids)} items, {len(names)} annotators) ===")
    print(f"{'annotator':<12}{'acc':>7}{'AI-recall':>11}{'human-FPR':>11}{'AUROC':>8}")
    accs = []
    for a in names:
        m = _metrics(y, guess[a], signed[a])
        out["annotators"][a] = m
        accs.append(m["accuracy"])
        print(f"{a:<12}{m['accuracy']:>7.3f}{m['ai_recall']:>11.3f}"
              f"{m['human_fpr']:>11.3f}{m['auroc']:>8.3f}")
    accs = np.array(accs)
    out["floor"] = {"mean_accuracy": float(accs.mean()), "sd_accuracy": float(accs.std(ddof=1)),
                    "min": float(accs.min()), "max": float(accs.max())}
    print(f"{'mean+/-SD':<12}{accs.mean():>7.3f}{'  (SD ' + format(accs.std(ddof=1), '.3f') + ')':>30}")

    # ---- consensus: majority vote (tie -> AI) + soft mean-confidence score ----
    G = np.stack([guess[a] for a in names])          # (raters, items)
    S = np.stack([signed[a] for a in names])
    ai_votes = G.sum(axis=0)
    maj_guess = (ai_votes >= (len(names) / 2)).astype(int)
    soft = S.mean(axis=0)
    mc = _metrics(y, maj_guess, soft)
    out["consensus"] = {**mc, "note": "majority vote (tie->AI); AUROC from mean signed confidence"}
    print(f"{'majority':<12}{mc['accuracy']:>7.3f}{mc['ai_recall']:>11.3f}"
          f"{mc['human_fpr']:>11.3f}{mc['auroc']:>8.3f}")

    # ---- agreement ----
    votes = np.stack([len(names) - ai_votes, ai_votes], axis=1)  # (items, [human,ai])
    fk = _fleiss_kappa(votes)
    pair = [(G[i] == G[j]).mean() for i in range(len(names)) for j in range(i + 1, len(names))]
    out["agreement"] = {"fleiss_kappa": fk, "mean_pairwise_agreement": float(np.mean(pair))}
    print(f"\nagreement: Fleiss' kappa={fk:.3f}  mean pairwise raw agreement={np.mean(pair):.3f}")

    # ---- per-domain (soft consensus) ----
    print("\n=== per-domain (soft consensus) ===")
    print(f"{'domain':<14}{'n':>5}{'acc':>7}{'AUROC':>8}")
    for d in sorted(set(dom.tolist())):
        mask = dom == d
        md = _metrics(y[mask], maj_guess[mask], soft[mask])
        out["per_domain"][d] = md
        print(f"{d:<14}{md['n']:>5}{md['accuracy']:>7.3f}{md['auroc']:>8.3f}")

    Path("annotation/human_eval_results.json").write_text(json.dumps(out, indent=2))
    print("\nwrote annotation/human_eval_results.json")


if __name__ == "__main__":
    main()
