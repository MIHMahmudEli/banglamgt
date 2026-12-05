"""RQ3 controlled test (b): vary tokenization for a fixed scoring model (GPU).

Model weights, text and detector are held fixed; only the segmentation of the input changes.
Segmentation is coarsened-to-fine with BPE-dropout (Provilkov et al., 2020): each merge is
skipped with probability p, which yields a valid but finer segmentation of the same string
(decoding returns the identical text). For p in {0, 0.1, 0.25, 0.5, 0.75} we score the same
split_v2 test texts with Qwen2.5-7B and BLOOM-7B (4-bit NF4, max 1024 tokens -- the setting of
the submitted scores) and compute analytic Fast-DetectGPT, log-perplexity and log-rank.

If fragmentation itself caused transliteration robustness, raising fragmentation for a fixed
model should raise AUROC on romanized machine text; if it does not, the cross-backbone
correlation reflects other differences between the models (Bangla exposure, size, training).

Text groups (split_v2 test partition, fixed random samples):
  native_human (300), native_machine (300), romanized_machine (all transliteration-attacked
  machine texts), romanized_human_rule (the 300 native humans, romanized with the benchmark's
  romanizer), romanized_human_organic (all organic Banglish human texts).
BPE-dropout is stochastic; the realised tokens per word are recorded for every text.

Outputs: results/revision/rq3_dropout/scores_<model>_p<p>.parquet, rq3_dropout_summary.csv
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from common import OUT, ROOT, SEED, load_corpus, load_split

sys.path.insert(0, str(ROOT / "src"))
from banglamgt.attacks.transliterate import TransliterationAttack  # noqa: E402

MODELS = {"qwen7b": "Qwen/Qwen2.5-7B", "bloom7b": "bigscience/bloom-7b1"}
DROPOUT = [0.0, 0.1, 0.25, 0.5, 0.75]
N_NATIVE = 300
MAX_LEN = 1024
D = OUT / "rq3_dropout"
PROTOCOLS = {  # name: (negative groups, positive groups)
    "clean_native": (["native_human"], ["native_machine"]),
    "legacy_native": (["native_human"], ["romanized_machine"]),
    "romanized_rule": (["romanized_human_rule"], ["romanized_machine"]),
    "romanized_org": (["romanized_human_organic"], ["romanized_machine"]),
    "romanized_all": (["romanized_human_rule", "romanized_human_organic"],
                      ["romanized_machine"]),
}


def romanize(sid: str, text: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:12],
                                    16))
    return TransliterationAttack(noise_p=0.3).attack(text, rng).text


def text_groups() -> pd.DataFrame:
    c = load_corpus("t1").merge(load_split()[["sample_id", "split"]], on="sample_id")
    te = c[c.split == "test"]
    nat = te[(te.attack == "clean") & (te.domain != "banglish")]
    nh = nat[nat.label == 0].sample(N_NATIVE, random_state=SEED)
    nm = nat[nat.label == 1].sample(N_NATIVE, random_state=SEED)
    parts = [
        nh.assign(group="native_human"),
        nm.assign(group="native_machine"),
        te[(te.attack == "translit") & (te.label == 1)].assign(group="romanized_machine"),
        nh.assign(group="romanized_human_rule", sample_id=nh.sample_id + "-translit-v2",
                  text=[romanize(s, t) for s, t in zip(nh.sample_id, nh.text, strict=True)]),
        te[(te.attack == "clean") & (te.domain == "banglish") & (te.label == 0)].assign(
            group="romanized_human_organic"),
    ]
    g = pd.concat(parts, ignore_index=True)[["sample_id", "group", "label", "domain", "text"]]
    g["label"] = g.group.isin(["native_machine", "romanized_machine"]).astype(int)
    return g


CHUNK = 128  # positions per chunk: bounds fp32 vocab-sized temporaries (BLOOM vocab 250k)


def score_ids(model, ids):
    """Fast-DetectGPT (analytic), mean log-prob and mean -log-rank for one token sequence.

    Identical to the full-sequence computation, but the vocabulary-sized fp32 tensors are
    built CHUNK positions at a time, so peak memory stays small for 250k-vocabulary models.
    """
    import torch

    x = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        logits = model(x).logits[0, :-1]
        tgt = x[0, 1:]
        lp_s = mu_s = var_s = lr_s = 0.0
        for i in range(0, len(tgt), CHUNK):
            lg = logits[i:i + CHUNK].float()
            t = tgt[i:i + CHUNK, None]
            logp = torch.log_softmax(lg, -1)
            lp = logp.gather(1, t)[:, 0]
            prob = logp.exp()
            mu = (prob * logp).sum(-1)
            var = ((prob * logp ** 2).sum(-1) - mu ** 2).clamp(min=0)
            rank = (lg > lg.gather(1, t)).sum(-1).float()
            lp_s += lp.sum().item()
            mu_s += mu.sum().item()
            var_s += var.sum().item()
            lr_s += torch.log(rank + 1).sum().item()
            del lg, logp, prob
        n = len(tgt)
        del logits
    return ((lp_s - mu_s) / (var_s + 1e-8) ** 0.5, lp_s / n, -lr_s / n)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--summary-only", action="store_true",
                    help="skip scoring; rebuild the summary from existing score files")
    args = ap.parse_args()

    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    D.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        g = text_groups()
        print(g.group.value_counts().to_string(), flush=True)
        n_words = g.text.str.split().str.len().clip(lower=1).values

    for short, repo in MODELS.items():
        if args.summary_only or short not in args.models:
            continue
        todo = [p for p in DROPOUT if not (D / f"scores_{short}_p{p}.parquet").exists()]
        if not todo:
            continue
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(
            repo, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)).eval()
        for p in todo:
            tok.backend_tokenizer.model.dropout = p if p > 0 else None
            t0, rows = time.time(), []
            for text, nw in zip(g.text, n_words, strict=True):
                full = tok(text, add_special_tokens=False)["input_ids"]
                ids = full[:MAX_LEN]
                if len(ids) < 2:
                    rows.append((len(full) / nw, np.nan, np.nan, np.nan))
                    continue
                rows.append((len(full) / nw, *score_ids(model, ids)))
            out = g[["sample_id", "group", "label", "domain"]].copy()
            out[["tokens_per_word", "fastdetectgpt", "logppl", "logrank"]] = rows
            out["model"], out["dropout"] = short, p
            out.to_parquet(D / f"scores_{short}_p{p}.parquet", index=False)
            auc = {}
            for name, (neg, pos) in PROTOCOLS.items():
                s = out[out.group.isin(neg + pos)].dropna(subset=["fastdetectgpt"])
                auc[name] = roc_auc_score(s.group.isin(pos), s.fastdetectgpt)
            print(f"{short} p={p}: {(time.time() - t0) / 60:.1f} min; tokens/word "
                  + str(out.groupby("group").tokens_per_word.mean().round(2).to_dict())
                  + "; Fast-DetectGPT AUROC " + str({k: round(v, 3) for k, v in auc.items()}),
                  flush=True)
        del model
        torch.cuda.empty_cache()
        import shutil
        from huggingface_hub import constants
        shutil.rmtree(constants.HF_HUB_CACHE, ignore_errors=True)  # free disk for next model

    # summary with bootstrap CIs ----------------------------------------------------------
    from common import bootstrap_auroc

    allp = pd.concat([pd.read_parquet(f) for f in sorted(D.glob("scores_*.parquet"))])
    rows = []
    for (m, p), s in allp.groupby(["model", "dropout"]):
        frag = s.groupby("group").tokens_per_word.mean()
        for det in ["fastdetectgpt", "logppl", "logrank"]:
            for name, (neg, pos) in PROTOCOLS.items():
                ss = s[s.group.isin(neg + pos)].dropna(subset=[det])
                y = ss.group.isin(pos).astype(int).values
                a, lo, hi = bootstrap_auroc(y, ss[det].values, n=500)
                rows.append(dict(model=m, dropout=p, detector=det, protocol=name,
                                 auroc=a, ci_lo=lo, ci_hi=hi,
                                 frag_native=frag.get("native_machine"),
                                 frag_romanized=frag.get("romanized_machine")))
    pd.DataFrame(rows).round(4).to_csv(OUT / "rq3_dropout_summary.csv", index=False)
    print("summary written", flush=True)


if __name__ == "__main__":
    main()
