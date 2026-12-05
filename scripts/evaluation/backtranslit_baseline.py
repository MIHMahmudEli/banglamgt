"""Back-transliteration defence for the fine-tuned encoders (Reviewer 1.5 / Reviewer 2.3).

Defence: if a text is written mostly in Latin script (Latin share of letters > 0.5), convert it
to Bengali script with the Avro phonetic scheme (``avro.py``) -- the scheme Bangladeshi users
type romanized Bangla in -- and classify the converted text with the unchanged encoder.
Native-script texts pass through untouched.

Each submitted encoder run (XLM-R and BanglaBERT, seeds 42-44) is evaluated on its own
held-out test texts only (attacked texts whose parent is in that run's clean test split).
Romanized human negatives = romanized human controls of held-out parents plus every other
native-script test human document romanized with the benchmark's own romanizer (same
procedure as the machine side), and organic Banglish human test documents.
All texts are re-scored here in fp32 (the stored predictions came from fp16 inference;
differences are <0.02 in probability and are checked), so every comparison uses
scores from one inference setting. Threshold tau = 1% FPR on clean native-script test humans,
frozen.

Outputs: results/revision/backtranslit_per_run.csv, backtranslit_summary.csv,
         backtranslit_scores.parquet (every newly scored text)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, OUT, ROOT, SEED, bootstrap_auroc, load_corpus, threshold_at_fpr

sys.path.insert(0, str(ROOT / "src"))
from banglamgt.attacks.transliterate import TransliterationAttack  # noqa: E402
from banglamgt.utils.scriptcheck import lang_profile  # noqa: E402

RUNS = ["TASK_001_xlmr_s42", "TASK_002_xlmr_s43", "TASK_003_xlmr_s44",
        "TASK_004_banglabert_s42", "TASK_005_banglabert_s43", "TASK_006_banglabert_s44"]
MODELS = ROOT / "models" / "experiments"
PRED = DATA / "predictions"


def is_romanized(text: str) -> bool:
    p = lang_profile(text)
    letters = p["bangla"] + p["latin"]
    return letters > 0 and p["latin"] / letters > 0.5


def back_transliterate(text: str) -> str:
    import avro

    return avro.parse(text)


def romanize(sid: str, text: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}:{sid}".encode()).hexdigest()[:12],
                                    16))
    return TransliterationAttack(noise_p=0.3).attack(text, rng).text


class Encoder:
    def __init__(self, run: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(8)
        path = MODELS / run / "best_model"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval().to(self.dev)
        self.torch = torch

    def __call__(self, texts: list[str], bs: int = 16) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])
        out = np.empty(len(texts))
        with self.torch.inference_mode():
            for i in range(0, len(texts), bs):
                idx = order[i:i + bs]
                enc = self.tok([texts[j] for j in idx], truncation=True, max_length=512,
                               padding=True, return_tensors="pt").to(self.dev)
                p = self.torch.softmax(self.model(**enc).logits.float(), dim=-1)[:, 1]
                out[idx] = p.cpu().numpy()
        return out


def evaluate_run(run: str, corpus_text: pd.Series, roman_cache: dict) -> tuple[list, list]:
    pred = pd.read_parquet(PRED / f"{run}.parquet")
    clean = pred[pred.split == "clean"]
    test_ids = set(clean.sample_id)
    enc = Encoder(run)
    clean = clean.copy()
    stored = clean.prob_ai.values
    clean["prob_ai"] = enc([corpus_text[s] for s in clean.sample_id])
    from sklearn.metrics import roc_auc_score

    diff = float(np.abs(clean.prob_ai.values - stored).max())
    rho = float(pd.Series(clean.prob_ai.values).corr(pd.Series(stored), method="spearman"))
    # sanity: the checkpoint must reproduce the stored clean-test AUROC (individual
    # probabilities differ slightly because the stored ones came from fp16 inference)
    d_auc = abs(roc_auc_score(clean.true_label, clean.prob_ai)
                - roc_auc_score(clean.true_label, stored))
    assert d_auc < 0.01, f"{run}: re-scored clean AUROC differs from stored ({d_auc:.4f})"
    h = clean[clean.true_label == 0]
    h_nat, h_org = h[h.domain != "banglish"], h[h.domain == "banglish"]
    m = clean[clean.true_label == 1]
    m_nat, m_bgl = m[m.domain != "banglish"], m[m.domain == "banglish"]
    tau = threshold_at_fpr(h_nat.prob_ai.values, 0.01)

    tr = pred[pred.split == "atk_translit"].copy()
    tr["parent"] = tr.sample_id.str.rsplit("-", n=1).str[0]
    tr = tr[tr.parent.isin(test_ids)]
    m_rom = tr[tr.true_label == 1]
    ctrl = tr[tr.true_label == 0]  # submitted romanized human controls (held-out)
    # romanize every other native-script test human with the attack's own romanizer
    new_h = h_nat[~h_nat.sample_id.isin(ctrl.parent)]
    for sid in new_h.sample_id:
        if sid not in roman_cache:
            roman_cache[sid] = romanize(sid, corpus_text[sid])

    # texts and scores ---------------------------------------------------------------
    t_mrom = [corpus_text[s] for s in m_rom.sample_id]
    t_ctrl = [corpus_text[s] for s in ctrl.sample_id]
    m_rom = m_rom.assign(prob_ai=enc(t_mrom))
    ctrl = ctrl.assign(prob_ai=enc(t_ctrl)) if len(ctrl) else ctrl
    t_newh = [roman_cache[s] for s in new_h.sample_id]
    t_org = [corpus_text[s] for s in h_org.sample_id]
    t_bgl = [corpus_text[s] for s in m_bgl.sample_id]

    def defended(texts, stored=None):
        """Scores after the defence; texts not detected as romanized keep their score."""
        flags = [is_romanized(t) for t in texts]
        conv = [back_transliterate(t) for t, f in zip(texts, flags, strict=True) if f]
        s = np.array(stored, dtype=float) if stored is not None else enc(texts)
        if conv:
            s[np.where(flags)[0]] = enc(conv)
        return s, float(np.mean(flags)) if flags else np.nan

    s_newh_raw = enc(t_newh)
    raw = {
        "m_rom": m_rom.prob_ai.values, "ctrl": ctrl.prob_ai.values, "newh": s_newh_raw,
        "org": h_org.prob_ai.values, "bgl": m_bgl.prob_ai.values,
        "h_nat": h_nat.prob_ai.values, "m_nat": m_nat.prob_ai.values,
    }
    dfd, det = {}, {}
    dfd["m_rom"], det["m_rom"] = defended(t_mrom, m_rom.prob_ai.values)
    dfd["ctrl"], det["ctrl"] = defended(t_ctrl, ctrl.prob_ai.values)
    dfd["newh"], det["newh"] = defended(t_newh, s_newh_raw)
    dfd["org"], det["org"] = defended(t_org, h_org.prob_ai.values)
    dfd["bgl"], det["bgl"] = defended(t_bgl, m_bgl.prob_ai.values)
    dfd["h_nat"], dfd["m_nat"] = raw["h_nat"], raw["m_nat"]  # native script: unchanged

    protocols = {
        "romanized_rule (rule-romanized human vs romanized machine)":
            (["ctrl", "newh"], ["m_rom"]),
        "romanized_org (organic Banglish human vs romanized machine)": (["org"], ["m_rom"]),
        "romanized_all": (["ctrl", "newh", "org"], ["m_rom"]),
        "banglish_native (organic Banglish human vs Banglish-generated machine)":
            (["org"], ["bgl"]),
        "mixed_pool (all test humans vs clean + romanized machine)":
            (["h_nat", "org", "ctrl", "newh"], ["m_nat", "bgl", "m_rom"]),
        "clean_native": (["h_nat"], ["m_nat"]),
    }
    rows = []
    for cond, sc in (("no defence", raw), ("back-transliteration", dfd)):
        for name, (neg, pos) in protocols.items():
            sn = np.concatenate([sc[k] for k in neg])
            sp = np.concatenate([sc[k] for k in pos])
            y = np.r_[np.zeros(len(sn)), np.ones(len(sp))]
            auc, lo, hi = bootstrap_auroc(y, np.r_[sn, sp], n=300)
            rows.append(dict(run=run, defence=cond, protocol=name, n_neg=len(sn), n_pos=len(sp),
                             auroc=auc, ci_lo=lo, ci_hi=hi, tpr_at_tau=float((sp > tau).mean()),
                             fpr_at_tau=float((sn > tau).mean())))
    for grp in ("ctrl", "newh", "org"):
        for cond, sc in (("no defence", raw), ("back-transliteration", dfd)):
            rows.append(dict(run=run, defence=cond, protocol=f"FPR on romanized human [{grp}]",
                             n_neg=len(sc[grp]), n_pos=0, auroc=np.nan,
                             fpr_at_tau=float((sc[grp] > tau).mean()) if len(sc[grp])
                             else np.nan))
    rows.append(dict(run=run, defence="back-transliteration", protocol="detector trigger rate",
                     n_neg=0, n_pos=0, auroc=np.nan, **{f"trig_{k}": v for k, v in det.items()}))
    scored = pd.DataFrame({
        "run": run,
        "sample_id": list(m_rom.sample_id) + list(ctrl.sample_id)
        + [f"{s}-translit-v2" for s in new_h.sample_id] + list(h_org.sample_id)
        + list(m_bgl.sample_id),
        "group": ["m_rom"] * len(m_rom) + ["ctrl"] * len(ctrl) + ["newh"] * len(new_h)
        + ["org"] * len(h_org) + ["bgl"] * len(m_bgl),
        "score_raw": np.concatenate([raw[k] for k in ("m_rom", "ctrl", "newh", "org", "bgl")]),
        "score_defended": np.concatenate([dfd[k] for k in ("m_rom", "ctrl", "newh", "org",
                                                           "bgl")]),
    })
    rows.append(dict(run=run, defence="-",
                     protocol="fp32 vs stored fp16: |dAUROC|, max|diff|, spearman", n_neg=0,
                     n_pos=0, auroc=d_auc, tpr_at_tau=diff, fpr_at_tau=rho))
    print(f"{run}: done (fp32 vs stored fp16: |dAUROC| = {d_auc:.4f}, max |diff| = "
          f"{diff:.4f}, spearman = {rho:.4f})", flush=True)
    return rows, [scored]


def main() -> None:
    corpus = load_corpus("t1")
    text = corpus.set_index("sample_id").text
    roman_cache: dict[str, str] = {}
    rows, scored = [], []
    for run in RUNS:
        r, s = evaluate_run(run, text, roman_cache)
        rows += r
        scored += s
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "backtranslit_per_run.csv", index=False)
    pd.concat(scored).to_parquet(OUT / "backtranslit_scores.parquet", index=False)
    res["model"] = res.run.str.extract(r"(xlmr|banglabert)")[0]
    summ = res[res.auroc.notna() | res.protocol.str.startswith("FPR")].groupby(
        ["model", "protocol", "defence"])[["n_neg", "n_pos", "auroc", "tpr_at_tau",
                                           "fpr_at_tau"]].agg(["mean", "std"]).round(4)
    summ.to_csv(OUT / "backtranslit_summary.csv")
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 70)
    flat = res[res.auroc.notna() | res.protocol.str.startswith("FPR")].groupby(
        ["model", "protocol", "defence"]).agg(
        auroc=("auroc", "mean"), sd=("auroc", "std"), tpr=("tpr_at_tau", "mean"),
        fpr=("fpr_at_tau", "mean"), n_neg=("n_neg", "mean"), n_pos=("n_pos", "mean")).round(3)
    print(flat.to_string())
    trig = res[res.protocol == "detector trigger rate"].filter(like="trig_").mean().round(3)
    print("\nshare of texts routed to back-transliteration:\n", trig.to_string())


if __name__ == "__main__":
    main()
