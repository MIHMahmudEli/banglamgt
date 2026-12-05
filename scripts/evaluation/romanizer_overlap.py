"""Spelling agreement between the attack romanizer and the independent romanizer.

For every clean native-script training text, both romanizers are applied (the attack with its
per-text seed, exactly as in train_encoders_v2.py). The outputs are aligned word by word (both
romanizers map one Bangla word to one Latin word). Reported, pooled and per class:

  token_share         share of word tokens spelled identically (attack with its noise model)
  token_share_nonoise the same against the attack's deterministic mapping (noise_p = 0)
  type_share          share of distinct Bangla word types whose independent spelling equals the
                      attack's spelling of the same word in the same position, counted once per type
  form_share          share of the distinct Latin word forms produced by the independent romanizer
                      that also occur among the forms produced by the attack

    python romanizer_overlap.py  ->  results/v2/romanizer_overlap.json
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from common import OUT, SEED, load_corpus, load_split
from train_encoders_v2 import romanize  # noqa: F401  (also puts src/ on sys.path)
from banglamgt.attacks.romanize_indep import romanize_independent
from banglamgt.attacks.transliterate import TransliterationAttack


def attack(sid: str, text: str, p: float) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:12], 16))
    return TransliterationAttack(noise_p=p).attack(text, rng).text


def main() -> None:
    df = load_corpus("t0").merge(load_split()[["sample_id", "split"]], on="sample_id")
    tr = df[(df.split == "train") & (df.attack == "clean") & (df.domain != "banglish")]
    tok = [0, 0]; tok0 = [0, 0]; skipped = 0
    types: dict[str, bool] = {}
    forms_a: set[str] = set(); forms_b: set[str] = set()
    for sid, text in zip(tr.sample_id, tr.text):
        src = text.split()
        a, a0, b = attack(sid, text, 0.3).split(), attack(sid, text, 0.0).split(), \
            romanize_independent(text).split()
        if not (len(a) == len(a0) == len(b) == len(src)):
            skipped += 1
            continue
        for w, x, x0, y in zip(src, a, a0, b):
            x, x0, y = x.lower(), x0.lower(), y.lower()
            tok[0] += x == y; tok[1] += 1
            tok0[0] += x0 == y; tok0[1] += 1
            types.setdefault(w, x == y)
            forms_a.add(x); forms_b.add(y)
    res = {"n_texts": int(len(tr)), "n_skipped_unaligned": skipped, "n_word_tokens": tok[1],
           "token_share": round(tok[0] / tok[1], 4), "token_share_nonoise": round(tok0[0] / tok0[1], 4),
           "type_share": round(sum(types.values()) / len(types), 4), "n_types": len(types),
           "form_share": round(len(forms_b & forms_a) / len(forms_b), 4), "n_forms_indep": len(forms_b)}
    (OUT / "romanizer_overlap.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
