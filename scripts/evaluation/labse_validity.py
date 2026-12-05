"""Semantic-validity audit of every attacked text (LaBSE), as defined in the paper's gate.

For each attacked text and its parent we compute
  * sim_doc  : cosine of LaBSE embeddings of the two documents, exactly as the validity
               gate defines it (sentence-transformers/LaBSE; inputs truncated at 256
               word pieces, i.e. the opening of long documents);
  * sim_sent : cosine of document embeddings obtained as the normalised mean of LaBSE
               sentence embeddings (covers the whole document);
  * len_ratio: attacked words / parent words.
The gate is Valid = [sim >= 0.80] * [0.6 <= len_ratio <= 1.5]. Transliteration is reported
for reference only (cross-script LaBSE similarity is not a meaning test).

Outputs: results/revision/labse_validity_per_text.csv, labse_validity_summary.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import OUT, load_corpus

THRESH, LEN_LO, LEN_HI = 0.80, 0.6, 1.5
SENT_SPLIT = r"(?<=[।!?\.])\s+"


def main() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/LaBSE")
    df = load_corpus("t0")
    text = df.set_index("sample_id").text
    atk = df[df.attack != "clean"].copy()
    atk["parent_text"] = atk.parent_id.map(text)
    assert atk.parent_text.notna().all()

    uniq = pd.unique(pd.concat([atk.text, atk.parent_text]))
    print(f"attacked texts: {len(atk)}, unique documents to embed: {len(uniq)}", flush=True)

    # document-level (gate as defined)
    emb_doc = model.encode(list(uniq), batch_size=32, normalize_embeddings=True,
                           show_progress_bar=True)
    doc = dict(zip(uniq, emb_doc, strict=True))

    # sentence-mean (whole-document coverage)
    sents, owner = [], []
    for i, t in enumerate(uniq):
        ss = [s for s in pd.Series([t]).str.split(SENT_SPLIT, regex=True).iloc[0] if s.strip()]
        ss = ss or [t]
        sents += ss
        owner += [i] * len(ss)
    print(f"sentences to embed: {len(sents)}", flush=True)
    emb_s = model.encode(sents, batch_size=64, normalize_embeddings=True,
                         show_progress_bar=True)
    owner = np.asarray(owner)
    sums = np.zeros((len(uniq), emb_s.shape[1]), dtype=np.float32)
    np.add.at(sums, owner, emb_s)
    sums /= np.linalg.norm(sums, axis=1, keepdims=True)
    sent = dict(zip(uniq, sums, strict=True))

    atk["sim_doc"] = [float(doc[a] @ doc[p]) for a, p in zip(atk.text, atk.parent_text,
                                                             strict=True)]
    atk["sim_sent"] = [float(sent[a] @ sent[p]) for a, p in zip(atk.text, atk.parent_text,
                                                               strict=True)]
    atk["len_ratio"] = atk.n_words / atk.parent_text.str.split().str.len()
    len_ok = atk.len_ratio.between(LEN_LO, LEN_HI)
    atk["valid_doc"] = (atk.sim_doc >= THRESH) & len_ok
    atk["valid_sent"] = (atk.sim_sent >= THRESH) & len_ok
    atk["source"] = np.where(atk.label == 1, "machine", "human_control")

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["sample_id", "parent_id", "attack", "source", "domain", "generator", "sim_doc",
            "sim_sent", "len_ratio", "valid_doc", "valid_sent"]
    atk[cols].to_csv(OUT / "labse_validity_per_text.csv", index=False)
    g = atk.groupby(["attack", "source"])
    summ = pd.DataFrame({
        "n": g.size(),
        "sim_doc_mean": g.sim_doc.mean(), "sim_doc_p05": g.sim_doc.quantile(0.05),
        "sim_sent_mean": g.sim_sent.mean(), "sim_sent_p05": g.sim_sent.quantile(0.05),
        "len_ok": g.len_ratio.apply(lambda r: r.between(LEN_LO, LEN_HI).mean()),
        "retained_doc": g.valid_doc.mean(), "retained_sent": g.valid_sent.mean(),
    }).round(4)
    summ.to_csv(OUT / "labse_validity_summary.csv")
    by_dom = atk[atk.source == "machine"].groupby(["attack", "domain"])[
        ["sim_doc", "sim_sent", "valid_doc", "valid_sent"]].mean().round(4)
    by_dom.to_csv(OUT / "labse_validity_by_domain.csv")
    pd.set_option("display.width", 200)
    print(summ.to_string())
    print(by_dom.to_string())


if __name__ == "__main__":
    main()
