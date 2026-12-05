"""SARD-full / SARD-lite on the canonical parent-grouped split (split_v2).

Changes relative to the submitted evaluation (Reviewers 1.1-1.4, 2.1-2.5):
  * one parent-grouped split; models train on clean *train* rows only; attacked texts are
    evaluated only if their source document is in the test partition;
  * thresholds are calibrated on *validation* humans (1% FPR) and frozen -- never on test;
  * transliteration is evaluated script-matched: romanized human vs romanized machine, using
    (i) every native-script val/test human document romanized with the benchmark's own
    transliteration attack (same romanizer as the machine side) and (ii) organic Banglish;
  * length control: paired truncation of each test machine text and its source human document
    to the shorter of the two, length-band AUROC, and a length-matched-training variant;
  * in-domain models for the short registers (social_short, banglish).

SARD-full needs scoring-LM features (F1/F3) that exist only for the 1,000 core human documents,
the machine texts, and (added in the revision) every core test text of the back-translation,
code-mixing and transliteration protocols, including the romanized core human documents; so
SARD-full is trained/evaluated on the core tier. SARD-lite (F2+F4, tokenizer-free) is
additionally trained with the 4,000 extra human documents.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, OUT, ROOT, SEED, bootstrap_auroc, load_corpus, load_split, threshold_at_fpr

sys.path.insert(0, str(ROOT / "src"))
from banglamgt.attacks.transliterate import TransliterationAttack  # noqa: E402
from banglamgt.features.stylometry import F2_KEYS, F4_KEYS, stylometry_features  # noqa: E402

BACKBONES = ["qwen7b", "bloom7b", "gpt2large"]
PPL = ["logppl", "logrank", "fastdetectgpt"]
LENGTH_CONFOUND = ["sty_n_words", "scr_log_nchars"]
F2 = [k for k in F2_KEYS if k not in LENGTH_CONFOUND]
F4 = [k for k in F4_KEYS if k not in LENGTH_CONFOUND]
F1 = [f"{d}_{bb}" for bb in BACKBONES for d in PPL] + [
    f"xdelta_{d}_{s}" for d in PPL for s in ("qb", "qg")]
F3 = [f"tokens_per_word_{bb}" for bb in BACKBONES]
CONFIGS = {"SARD-full": F1 + F3 + F2 + F4, "SARD-lite": F2 + F4}
BANDS = [(0, 100), (100, 200), (200, 300), (300, 10_000)]


def _rng_for(sid: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:12], 16))


def romanized_humans(df: pd.DataFrame) -> pd.DataFrame:
    """Romanize every native-script val/test human document lacking a romanized control."""
    have = set(df[(df.attack == "translit") & (df.label == 0)].parent_id)
    src = df[(df.attack == "clean") & (df.label == 0) & (df.domain != "banglish")
             & df.split.isin(["val", "test"]) & ~df.sample_id.isin(have)]
    atk = TransliterationAttack(noise_p=0.3)
    rows = []
    for r in src.itertuples():
        res = atk.attack(r.text, _rng_for(r.sample_id))
        rows.append(dict(sample_id=f"{r.sample_id}-translit", text=res.text, label=0,
                         domain=r.domain, generator="human", attack="translit",
                         parent_id=r.sample_id, root_id=r.root_id, split=r.split, tier=r.tier,
                         n_words=len(res.text.split()), synthetic_control=True))
    return pd.DataFrame(rows)


def lm_features() -> pd.DataFrame:
    """Scoring-LM features per text: the main score files plus the scores added in the revision
    (scores_fill_<backbone>: core test texts of the back-translation, code-mixing and
    transliteration protocols that lacked them; scores_zs_extra_<backbone>: romanized val/test
    human documents and attacked texts, all at the standard 1,024-token setting)."""
    base = None
    for bb in BACKBONES:
        parts = [DATA / "scores" / f"scores_{bb}.parquet",
                 DATA / "scores" / f"scores_fill_{bb}.parquet",
                 DATA / "scores" / f"scores_zs_extra_{bb}.parquet"]
        s = pd.concat([pd.read_parquet(p) for p in parts if p.exists()], ignore_index=True)
        s = s.drop_duplicates("sample_id", keep="first")
        s = s[["sample_id", *PPL, "tokens_per_word"]].rename(
            columns={c: f"{c}_{bb}" for c in [*PPL, "tokens_per_word"]})
        base = s if base is None else base.merge(s, on="sample_id", how="inner")
    for d in PPL:
        base[f"xdelta_{d}_qb"] = base[f"{d}_qwen7b"] - base[f"{d}_bloom7b"]
        base[f"xdelta_{d}_qg"] = base[f"{d}_qwen7b"] - base[f"{d}_gpt2large"]
    return base


def add_style(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame([stylometry_features(t) for t in df.text], index=df.index)
    return pd.concat([df.drop(columns=[c for c in feats.columns if c in df.columns]), feats],
                     axis=1)


def truncate(text: str, k: int) -> str:
    return " ".join(text.split()[:k])


def fit(train: pd.DataFrame, feats: list[str]):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    m.fit(train[feats], train.label)
    return m


class Scorer:
    def __init__(self, name, model, feats, tau):
        self.name, self.model, self.feats, self.tau = name, model, feats, tau

    def __call__(self, d: pd.DataFrame) -> np.ndarray:
        if len(d) == 0:
            return np.array([])
        return self.model.predict_proba(d[self.feats])[:, 1]


def record(rows, sc: Scorer, protocol, neg: pd.DataFrame, pos: pd.DataFrame, **extra):
    sn, sp = sc(neg), sc(pos)
    y = np.r_[np.zeros(len(sn)), np.ones(len(sp))]
    auc, lo, hi = bootstrap_auroc(y, np.r_[sn, sp], n=500)
    rows.append(dict(detector=sc.name, protocol=protocol, n_neg=len(sn), n_pos=len(sp),
                     auroc=auc, ci_lo=lo, ci_hi=hi,
                     tpr_at_val1=float((sp > sc.tau).mean()) if len(sp) else np.nan,
                     fpr_at_val1=float((sn > sc.tau).mean()) if len(sn) else np.nan, **extra))


def main() -> None:
    corpus = load_corpus("t1")
    split = load_split()[["sample_id", "split", "tier"]]
    df = corpus.merge(split, on="sample_id", how="inner")
    df["synthetic_control"] = False
    syn = romanized_humans(df)
    df = pd.concat([df, syn], ignore_index=True)
    print(f"texts: {len(df)} (new romanized human controls: {len(syn)})")
    df = add_style(df)
    df = df.merge(lm_features(), on="sample_id", how="left")
    has_lm = df[F1 + F3].notna().all(axis=1)

    clean = df.attack == "clean"
    native = df.domain != "banglish"
    rows: list[dict] = []
    scorers: dict[str, Scorer] = {}

    for name, feats in CONFIGS.items():
        for tiers in (["core"], ["core", "extra"]):
            if name == "SARD-full" and "extra" in tiers:
                continue  # no scoring-LM features for extra human documents
            tag = name if tiers == ["core"] else f"{name}+extra"
            ok = df.tier.isin(tiers) & (has_lm if name == "SARD-full" else True)
            tr = df[clean & (df.split == "train") & ok]
            model = fit(tr, feats)
            val_h = df[clean & (df.split == "val") & (df.label == 0) & native & ok]
            sc = Scorer(tag, model, feats, 0.0)
            sc.tau = threshold_at_fpr(sc(val_h), 0.01)
            scorers[tag] = sc
            mdir = OUT / "models"
            mdir.mkdir(parents=True, exist_ok=True)
            fname = tag.lower().replace("+", "_plus_")
            model.booster_.save_model(str(mdir / f"{fname}.txt"))
            (mdir / f"{fname}.json").write_text(json.dumps(
                {"features": feats, "threshold_val_1pct_fpr": sc.tau, "train_tiers": tiers,
                 "seed": SEED}, indent=2))
            avail = has_lm if name == "SARD-full" else pd.Series(True, index=df.index)
            te = df[(df.split == "test") & avail]
            # test negatives: native-script humans (core + extra when the model can score them)
            h_nat = te[clean[te.index] & (te.label == 0) & native[te.index]
                       & te.tier.isin(tiers)]
            h_org = te[clean[te.index] & (te.label == 0) & ~native[te.index]
                       & te.tier.isin(tiers)]
            m_cl = te[clean[te.index] & (te.label == 1)]
            record(rows, sc, "clean", pd.concat([h_nat, h_org]), m_cl)
            record(rows, sc, "clean_native", h_nat, m_cl[m_cl.domain != "banglish"])
            record(rows, sc, "banglish_native", h_org, m_cl[m_cl.domain == "banglish"])
            for atk in ["paraphrase", "backtrans", "codemix", "translit"]:
                a = te[(te.attack == atk)]
                m_a = a[a.label == 1]
                if len(m_a) == 0:
                    continue
                record(rows, sc, f"{atk}_vs_native_human", h_nat, m_a)
                h_a = a[(a.label == 0) & a.tier.isin(tiers)]
                if atk == "codemix" and len(h_a):
                    record(rows, sc, "codemix_vs_codemixed_human", h_a, m_a)
                if atk == "translit":
                    record(rows, sc, "translit_romanized_rule", h_a, m_a)
                    record(rows, sc, "translit_romanized_rule_submitted_controls",
                           h_a[~h_a.synthetic_control.astype(bool)], m_a)
                    record(rows, sc, "translit_romanized_org", h_org, m_a)
                    record(rows, sc, "translit_romanized_all", pd.concat([h_a, h_org]), m_a)
                    record(rows, sc, "translit_mixed_pool",
                           pd.concat([h_nat, h_org, h_a]), pd.concat([m_cl, m_a]))
            # length bands on clean test (both classes inside the band)
            cl = pd.concat([h_nat, h_org, m_cl])
            for lo, hi in BANDS:
                b = cl[(cl.n_words >= lo) & (cl.n_words < hi)]
                record(rows, sc, f"clean_len_{lo}-{hi}", b[b.label == 0], b[b.label == 1])

    # ---- paired length-matched evaluation (SARD-lite; tokenizer-free so features can be
    # recomputed on truncated text without a GPU)
    texts = df.set_index("sample_id").text
    for tag in ["SARD-lite", "SARD-lite+extra"]:
        sc = scorers[tag]
        te_m = df[clean & (df.split == "test") & (df.label == 1)]
        pairs_h, pairs_m = [], []
        for r in te_m.itertuples():
            h = texts[r.root_id]
            k = min(len(h.split()), len(r.text.split()))
            pairs_h.append(dict(text=truncate(h, k), n_words=k, label=0, domain=r.domain))
            pairs_m.append(dict(text=truncate(r.text, k), n_words=k, label=1, domain=r.domain))
        ph, pm = add_style(pd.DataFrame(pairs_h)), add_style(pd.DataFrame(pairs_m))
        record(rows, sc, "clean_length_matched_pairs", ph, pm)
        for dom in ["wiki", "news", "qa_blog", "social_short", "banglish"]:
            record(rows, sc, f"clean_length_matched_pairs_{dom}", ph[ph.domain == dom],
                   pm[pm.domain == dom])

    # ---- length-matched training + evaluation (SARD-lite, core)
    def matched(part: str) -> pd.DataFrame:
        m = df[clean & (df.split == part) & (df.label == 1) & (df.tier == "core")]
        out = []
        for r in m.itertuples():
            h = texts[r.root_id]
            k = min(len(h.split()), len(r.text.split()))
            out += [dict(text=truncate(h, k), n_words=k, label=0, domain=r.domain),
                    dict(text=truncate(r.text, k), n_words=k, label=1, domain=r.domain)]
        return add_style(pd.DataFrame(out))

    mtr, mva, mte = matched("train"), matched("val"), matched("test")
    lm = fit(mtr, CONFIGS["SARD-lite"])
    sc = Scorer("SARD-lite (length-matched training)", lm, CONFIGS["SARD-lite"], 0.0)
    sc.tau = threshold_at_fpr(sc(mva[mva.label == 0]), 0.01)
    record(rows, sc, "clean_length_matched_pairs", mte[mte.label == 0], mte[mte.label == 1])
    for dom in ["wiki", "news", "qa_blog", "social_short", "banglish"]:
        record(rows, sc, f"clean_length_matched_pairs_{dom}", mte[(mte.label == 0)
               & (mte.domain == dom)], mte[(mte.label == 1) & (mte.domain == dom)])

    # ---- in-domain models for the short registers
    for dom in ["social_short", "banglish"]:
        for name, feats in CONFIGS.items():
            ok = has_lm if name == "SARD-full" else df.tier == "core"
            dd = df[clean & ok & (df.domain == dom) & (df.tier == "core")]
            model = fit(dd[dd.split == "train"], feats)
            sc = Scorer(f"{name} (in-domain {dom})", model, feats, 0.0)
            sc.tau = threshold_at_fpr(sc(dd[(dd.split == "val") & (dd.label == 0)]), 0.01)
            t = dd[dd.split == "test"]
            record(rows, sc, f"clean_in_domain_{dom}", t[t.label == 0], t[t.label == 1])

    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "sard_v2.csv", index=False)
    meta = dict(seed=SEED, n_texts=int(len(df)), n_synthetic_romanized_humans=int(len(syn)),
                thresholds={k: v.tau for k, v in scorers.items()},
                features={k: v for k, v in CONFIGS.items()})
    Path(OUT / "sard_v2_meta.json").write_text(json.dumps(meta, indent=2))
    pd.set_option("display.width", 230, "display.max_rows", 400)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
