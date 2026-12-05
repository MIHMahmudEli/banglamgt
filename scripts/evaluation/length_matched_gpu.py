"""Length-matched re-evaluation of the zero-shot detectors and fine-tuned encoders (GPU).

Reviewer 1.3 asked for every detector to be evaluated on texts truncated to matched length.
The pairs are exactly those of the SARD-lite length-matched evaluation (sard_v2.py): every
clean test machine text of split_v2 and its source human document, both truncated at word
level to the length of the shorter one (430 pairs). Each pair item is also scored at full
length, so truncated and untruncated AUROC are measured on the same items.

  zeroshot --models qwen7b bloom7b ...  : the submitted scoring setup (scoring_lm.ScoringLM:
      4-bit NF4, max 1024 tokens; log-perplexity, log-rank, analytic Fast-DetectGPT)
  encoder --run xlmr_s42                : loads results/v2/encoders_v2/<run>/best_model
      (trained by train_encoders_v2.py) and scores with the training script's inference
      setting (fp32, max 512 tokens)

Outputs under results/v2/length_matched/: pairs.parquet, scores_<name>.parquet
(sample_id, pair_id, label, domain, version in {matched, full}, score columns).
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from common import OUT, ROOT, load_corpus, load_split

sys.path.insert(0, str(ROOT / "src"))

ZS_MODELS = {
    "qwen7b": "Qwen/Qwen2.5-7B",
    "bloom7b": "bigscience/bloom-7b1",
    "bloomz7b": "bigscience/bloomz-7b1",
    "xglm": "facebook/xglm-4.5B",
    "mgpt": "ai-forever/mGPT",
    "mistral7b": "mistralai/Mistral-7B-v0.1",
    "gpt2large": "openai-community/gpt2-large",
}
D = OUT / "length_matched"


def truncate(text: str, k: int) -> str:
    return " ".join(text.split()[:k])


def build_pairs() -> pd.DataFrame:
    """Same construction as sard_v2.py (clean test machine texts, all tiers)."""
    corpus = load_corpus("t1")
    split = load_split()[["sample_id", "split", "tier"]]
    df = corpus.merge(split, on="sample_id", how="inner")
    texts = df.set_index("sample_id").text
    te_m = df[(df.attack == "clean") & (df.split == "test") & (df.label == 1)]
    rows = []
    for i, r in enumerate(te_m.sort_values("sample_id").itertuples()):
        h = texts[r.root_id]
        k = min(len(h.split()), len(r.text.split()))
        for lab, sid, full in [(0, r.root_id, h), (1, r.sample_id, r.text)]:
            rows.append(dict(pair_id=i, sample_id=sid, label=lab, domain=r.domain,
                             generator=r.generator, n_words_matched=k, version="matched",
                             text=truncate(full, k)))
            rows.append(dict(pair_id=i, sample_id=sid, label=lab, domain=r.domain,
                             generator=r.generator, n_words_matched=k, version="full",
                             text=full))
    pairs = pd.DataFrame(rows)
    key = "|".join(f"{p}:{s}:{k}" for p, s, k in
                   pairs[pairs.version == "matched"][["pair_id", "sample_id",
                                                      "n_words_matched"]].values)
    print(f"pairs: {pairs.pair_id.nunique()}; domains "
          + str(pairs[(pairs.label == 1) & (pairs.version == 'matched')]
                .domain.value_counts().to_dict())
          + f"; fingerprint {hashlib.sha256(key.encode()).hexdigest()[:16]}", flush=True)
    return pairs, hashlib.sha256(key.encode()).hexdigest()[:16]


def quick_auroc(out: pd.DataFrame, cols: list[str]) -> None:
    from sklearn.metrics import roc_auc_score

    for c in cols:
        msg = []
        for v in ["full", "matched"]:
            s = out[(out.version == v)].dropna(subset=[c])
            msg.append(f"{v} {roc_auc_score(s.label, s[c]):.3f}")
        print(f"  {c}: AUROC " + ", ".join(msg), flush=True)


def run_zeroshot(pairs: pd.DataFrame, models: list[str]) -> None:
    import torch

    from banglamgt.detectors.scoring_lm import ScoringLM
    from banglamgt.detectors.zeroshot import all_scores

    uniq = pairs.drop_duplicates("text")[["text"]].reset_index(drop=True)
    for short in models:
        f = D / f"scores_{short}.parquet"
        if f.exists():
            print(f"{short}: already done", flush=True)
            continue
        lm = ScoringLM(ZS_MODELS[short])
        lm._ensure()
        res = []
        for n, t in enumerate(uniq.text):
            try:
                res.append(all_scores(lm.token_stats(t)))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                res.append(dict(logppl=np.nan, logrank=np.nan, fastdetectgpt=np.nan))
            if (n + 1) % 200 == 0:
                print(f"  {short}: {n + 1}/{len(uniq)} texts", flush=True)
        sc = pd.concat([uniq, pd.DataFrame(res)], axis=1)
        out = pairs.merge(sc, on="text", how="left").drop(columns="text")
        out["model"] = short
        out.to_parquet(f, index=False)
        print(f"{short}: done; missing scores {int(out.fastdetectgpt.isna().sum())}", flush=True)
        quick_auroc(out, ["logppl", "logrank", "fastdetectgpt"])
        del lm
        torch.cuda.empty_cache()
        import shutil

        from huggingface_hub import constants
        shutil.rmtree(constants.HF_HUB_CACHE, ignore_errors=True)  # free disk for next model


def run_encoder(pairs: pd.DataFrame, run: str) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    mdir = OUT / "encoders_v2" / run / "best_model"
    assert mdir.exists(), f"no checkpoint at {mdir}: run train_encoders_v2.py first"
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir).to("cuda").eval()
    texts = pairs.text.values
    order = np.argsort([len(t) for t in texts])
    prob = np.empty(len(texts))
    with torch.inference_mode():
        for i in range(0, len(order), 64):
            j = order[i:i + 64]
            enc = tok(list(texts[j]), truncation=True, max_length=512, padding=True,
                      return_tensors="pt").to("cuda")
            prob[j] = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    out = pairs.drop(columns="text").assign(prob_ai=prob, model=run)
    out.to_parquet(D / f"scores_{run}.parquet", index=False)
    print(f"{run}: done", flush=True)
    quick_auroc(out, ["prob_ai"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pairs", "zeroshot", "encoder"])
    ap.add_argument("--models", nargs="+", default=["qwen7b"], choices=list(ZS_MODELS))
    ap.add_argument("--run")
    ap.add_argument("--expect", help="pair fingerprint to require (stops on mismatch)")
    args = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    pairs, fp = build_pairs()
    assert not args.expect or fp == args.expect, f"pair set differs: {fp} != {args.expect}"
    pairs.drop(columns="text").to_parquet(D / "pairs.parquet", index=False)
    if args.mode == "zeroshot":
        run_zeroshot(pairs, args.models)
    elif args.mode == "encoder":
        run_encoder(pairs, args.run)


if __name__ == "__main__":
    main()
