"""RQ3 controlled test (a): fragmentation measured on the text actually scored (CPU).

For each of the seven scoring backbones' tokenizers we measure subword tokens per word on the
split_v2 test partition separately for
  * native-script text (clean human + machine, Banglish domain excluded),
  * romanized machine text (transliteration attack),
  * romanized human text (rule-romanized human documents and organic Banglish),
and relate Fast-DetectGPT AUROC to fragmentation across backbones.

BLOOM-7B and BLOOMZ-7B share one tokenizer, so they enter the correlations as a single point
(their AUROCs averaged): n = 6 independent tokenizers. With n = 6 we report exact permutation
p-values (all 720 orderings) for Pearson r and Spearman rho.

Outputs: results/revision/rq3_fragmentation_by_text.csv, rq3_fragmentation_correlations.csv
"""

from __future__ import annotations

import hashlib
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from common import OUT, ROOT, SEED, load_corpus, load_split

sys.path.insert(0, str(ROOT / "src"))
from banglamgt.attacks.transliterate import TransliterationAttack  # noqa: E402

TOKENIZERS = {  # backbone short name -> tokenizer repo (BLOOMZ uses BLOOM's tokenizer)
    "bloom7b": "bigscience/bloom-7b1",
    "xglm": "facebook/xglm-4.5B",
    "mgpt": "ai-forever/mGPT",
    "qwen7b": "Qwen/Qwen2.5-7B",
    "mistral7b": "mistralai/Mistral-7B-v0.1",
    "gpt2large": "openai-community/gpt2-large",
}
PROTOCOLS = ["legacy_native", "romanized_rule", "romanized_org", "romanized_all",
             "mixed_pool", "clean_native"]


def romanize(sid: str, text: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:12],
                                    16))
    return TransliterationAttack(noise_p=0.3).attack(text, rng).text


def perm_test(x: np.ndarray, y: np.ndarray, fn) -> tuple[float, float]:
    obs = fn(x, y)
    perms = [fn(x, np.array(p)) for p in itertools.permutations(y)]
    return obs, float(np.mean([abs(v) >= abs(obs) - 1e-12 for v in perms]))


def main() -> None:
    from transformers import AutoTokenizer

    corpus = load_corpus("t1").merge(load_split()[["sample_id", "split"]], on="sample_id")
    te = corpus[corpus.split == "test"]
    nat = te[(te.attack == "clean") & (te.domain != "banglish")]
    groups = {
        "native_human": nat[nat.label == 0].text.tolist(),
        "native_machine": nat[nat.label == 1].text.tolist(),
        "romanized_machine": te[(te.attack == "translit") & (te.label == 1)].text.tolist(),
        "romanized_human_rule": [romanize(s, t) for s, t in
                                 zip(nat[nat.label == 0].sample_id, nat[nat.label == 0].text,
                                     strict=True)],
        "romanized_human_organic": te[(te.attack == "clean") & (te.domain == "banglish")
                                      & (te.label == 0)].text.tolist(),
    }
    tok_kw = {"token": os.environ.get("HF_TOKEN")} if os.environ.get("HF_TOKEN") else {}
    rows = []
    for bb, repo in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo, **tok_kw)
        for g, texts in groups.items():
            n_tok = np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])
            n_w = np.array([max(len(t.split()), 1) for t in texts])
            rows.append(dict(backbone=bb, group=g, n=len(texts),
                             tokens_per_word=float(n_tok.sum() / n_w.sum()),
                             tokens_per_word_text_mean=float(np.mean(n_tok / n_w))))
        print(bb, "done", flush=True)
    frag = pd.DataFrame(rows)
    frag.to_csv(OUT / "rq3_fragmentation_by_text.csv", index=False)
    wide = frag.pivot(index="backbone", columns="group", values="tokens_per_word")
    wide["roman_over_native"] = (wide.romanized_machine / wide.native_machine)

    zs = pd.read_csv(OUT / "zeroshot_scriptmatched.csv")
    zs = zs[zs.detector == "fastdetectgpt"].copy()
    zs["backbone"] = zs.backbone.replace({"bloomz7b": "bloom7b"})  # shared tokenizer
    auc = zs.groupby(["backbone", "protocol"]).auroc.mean().unstack()

    pear = lambda a, b: stats.pearsonr(a, b)[0]  # noqa: E731
    spear = lambda a, b: stats.spearmanr(a, b)[0]  # noqa: E731
    out = []
    for fcol in ["native_machine", "romanized_machine", "romanized_human_rule",
                 "roman_over_native"]:
        for prot in PROTOCOLS:
            j = wide[[fcol]].join(auc[[prot]], how="inner").dropna()
            x, y = j[fcol].values, j[prot].values
            r, pr = perm_test(x, y, pear)
            rho, prho = perm_test(x, y, spear)
            out.append(dict(fragmentation=fcol, protocol=prot, n=len(j), pearson_r=r,
                            p_perm_r=pr, spearman_rho=rho, p_perm_rho=prho))
    res = pd.DataFrame(out).round(4)
    res.to_csv(OUT / "rq3_fragmentation_correlations.csv", index=False)
    pd.set_option("display.width", 200)
    print(wide.round(2).to_string())
    print(auc.round(3).to_string())
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
