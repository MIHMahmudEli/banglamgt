"""Fine-tune the supervised encoders on the canonical split (split_v2) -- GPU.

Same recipe as the submitted runs (3 epochs, batch 16, max length 512, AdamW lr 2e-5,
weight decay 0.01, 10% linear warm-up, gradient clipping 1.0, fp16 mixed precision, best
checkpoint by validation AUROC evaluated every 150 steps and at each epoch end). The only
change is the data protocol: every model and seed uses the same document-grouped split, and
training uses clean texts of the train partition only (attacked texts are never seen).

Scored afterwards (fp32 inference with the best checkpoint): every val/test text of split_v2
(clean and attacked), plus every native-script val/test human document romanized with the
benchmark's own romanizer (ids ``<sample_id>-translit-v2``) for script-matched evaluation.

--augment (romanization-augmented training, Reviewer 1.5): a fixed random half of the
native-script clean training texts of BOTH classes is added again in romanized form (benchmark
romanizer, per-text seeds), so script no longer separates the classes; the checkpoint is
selected on clean validation texts plus romanized copies of all native-script validation texts.
Runs are named <model>_aug_s<seed>.

--augment-romanizer independent: the same augmentation, but the romanized training and
validation copies come from an independent romanizer (src/banglamgt/attacks/romanize_indep.py:
OPTITRANS-based, inherent vowel written "a", no noise model) instead of the benchmark's attack
romanizer, so the attack's spelling conventions are seen only at test time. Runs are named
<model>_augind_s<seed>.

Outputs, per run, under results/revision/encoders_v2/<model>[_aug]_s<seed>/:
  predictions.parquet, history.json, best_model/ (weights + tokenizer)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time

import numpy as np
import pandas as pd

from common import OUT, ROOT, SEED, load_corpus, load_split

sys.path.insert(0, str(ROOT / "src"))
from banglamgt.attacks.romanize_indep import romanize_independent  # noqa: E402
from banglamgt.attacks.transliterate import TransliterationAttack  # noqa: E402

MODELS = {"xlmr": "xlm-roberta-base", "banglabert": "csebuetnlp/banglabert"}
CFG = dict(epochs=3, batch_size=16, max_length=512, lr=2e-5, weight_decay=0.01,
           warmup_ratio=0.10, max_grad_norm=1.0, eval_every=150)


def romanize(sid: str, text: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:12],
                                    16))
    return TransliterationAttack(noise_p=0.3).attack(text, rng).text


AUG_FRACTION = 0.5


def romanized_copies(frame: pd.DataFrame, romanizer: str = "benchmark") -> pd.DataFrame:
    if romanizer == "independent":
        texts = [romanize_independent(t) for t in frame.text]
        suffix = "-romind"
    else:
        texts = [romanize(s, t) for s, t in zip(frame.sample_id, frame.text, strict=True)]
        suffix = "-translit-v2"
    return frame.assign(text=texts, sample_id=frame.sample_id + suffix)


def build_frames(augment: bool = False, romanizer: str = "benchmark"):
    corpus = load_corpus("t1")
    split = load_split()[["sample_id", "split"]]
    df = corpus.merge(split, on="sample_id", how="inner")
    assert len(df) == len(split), "split_v2 ids missing from the corpus"
    train = df[(df.split == "train") & (df.attack == "clean")]
    val = df[(df.split == "val") & (df.attack == "clean")]
    score = df[df.split.isin(["val", "test"])].copy()
    nat_h = score[(score.attack == "clean") & (score.label == 0) & (score.domain != "banglish")]
    rom = romanized_copies(nat_h).assign(attack="translit_synthetic_human")
    score = pd.concat([score, rom], ignore_index=True)
    if augment:
        nat_tr = train[train.domain != "banglish"]
        pick = nat_tr.sample(frac=AUG_FRACTION, random_state=SEED)
        train = pd.concat([train, romanized_copies(pick, romanizer).assign(
            attack="translit_aug")], ignore_index=True)
        val = pd.concat([val, romanized_copies(val[val.domain != "banglish"], romanizer).assign(
            attack="translit_aug")], ignore_index=True)
    return train, val, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["xlmr", "banglabert"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--augment-romanizer", choices=["benchmark", "independent"],
                    default="benchmark")
    args = ap.parse_args()

    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    dev = "cuda"
    assert torch.cuda.is_available(), "GPU required"
    train, val, score = build_frames(args.augment, args.augment_romanizer)
    print(f"train {len(train)} (machine {train.label.sum()}), val {len(val)}, "
          f"scored {len(score)}", flush=True)

    for short in args.models:
        tok = AutoTokenizer.from_pretrained(MODELS[short])

        def batches(frame, bs, shuffle, rng=None):
            idx = np.arange(len(frame))
            if shuffle:
                rng.shuffle(idx)
            else:  # length-sorted for fast inference; order restored by the caller
                idx = np.argsort(frame.text.str.len().values)
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                enc = tok(list(frame.text.values[j]), truncation=True,
                          max_length=CFG["max_length"], padding=True, return_tensors="pt")
                yield j, enc, torch.tensor(frame.label.values[j], dtype=torch.long)

        def predict(model, frame):
            model.eval()
            out = np.empty(len(frame))
            with torch.inference_mode():
                for j, enc, _ in batches(frame, 64, shuffle=False):
                    logits = model(**enc.to(dev)).logits.float()
                    out[j] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
            model.train()
            return out

        for seed in args.seeds:
            tag = ("" if not args.augment else
                   "_augind" if args.augment_romanizer == "independent" else "_aug")
            run = f"{short}{tag}_s{seed}"
            rdir = OUT / "encoders_v2" / run
            if (rdir / "predictions.parquet").exists():
                print(f"{run}: already done, skipping", flush=True)
                continue
            rdir.mkdir(parents=True, exist_ok=True)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)

            model = AutoModelForSequenceClassification.from_pretrained(
                MODELS[short], num_labels=2).to(dev)
            no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
            groups = [
                {"params": [p for n, p in model.named_parameters()
                            if not any(k in n for k in no_decay)],
                 "weight_decay": CFG["weight_decay"]},
                {"params": [p for n, p in model.named_parameters()
                            if any(k in n for k in no_decay)], "weight_decay": 0.0}]
            opt = torch.optim.AdamW(groups, lr=CFG["lr"])
            steps_per_epoch = int(np.ceil(len(train) / CFG["batch_size"]))
            total = steps_per_epoch * CFG["epochs"]
            sched = get_linear_schedule_with_warmup(opt, int(CFG["warmup_ratio"] * total), total)
            scaler = torch.amp.GradScaler("cuda")

            best, history, step, t0 = -1.0, [], 0, time.time()

            def evaluate(tag):
                nonlocal best
                auc = float(roc_auc_score(val.label.values, predict(model, val)))
                history.append(dict(step=step, tag=tag, val_auroc=auc,
                                    minutes=round((time.time() - t0) / 60, 1)))
                if auc > best:
                    best = auc
                    model.save_pretrained(rdir / "best_model")
                    tok.save_pretrained(rdir / "best_model")
                print(f"{run} step {step}/{total} val AUROC {auc:.4f} (best {best:.4f})",
                      flush=True)

            model.train()
            for epoch in range(CFG["epochs"]):
                for _, enc, y in batches(train, CFG["batch_size"], shuffle=True, rng=rng):
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = torch.nn.functional.cross_entropy(
                            model(**enc.to(dev)).logits.float(), y.to(dev))
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["max_grad_norm"])
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    step += 1
                    if step % CFG["eval_every"] == 0:
                        evaluate(f"step{step}")
                evaluate(f"epoch{epoch + 1}")

            del model, opt
            torch.cuda.empty_cache()
            best_model = AutoModelForSequenceClassification.from_pretrained(
                rdir / "best_model").to(dev)
            preds = score[["sample_id", "split", "attack", "label", "domain", "generator",
                           "n_words"]].copy()
            preds["prob_ai"] = predict(best_model, score)
            preds.to_parquet(rdir / "predictions.parquet", index=False)
            json.dump(dict(run=run, base_model=MODELS[short], seed=seed, config=CFG,
                           augment=args.augment, aug_fraction=AUG_FRACTION if args.augment else 0,
                           augment_romanizer=args.augment_romanizer if args.augment else None,
                           n_train=len(train), n_val=len(val), best_val_auroc=best,
                           history=history), open(rdir / "history.json", "w"), indent=1)
            te = preds[(preds.split == "test") & (preds.attack == "clean")]
            print(f"{run}: done in {(time.time() - t0) / 60:.1f} min; best val AUROC "
                  f"{best:.4f}; clean test AUROC "
                  f"{roc_auc_score(te.label, te.prob_ai):.4f}", flush=True)
            del best_model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
