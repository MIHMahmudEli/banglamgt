"""Build the blinded native-speaker naturalness rating (Reviewer 1.9).

Four sources, 30 items each, drawn with a fixed seed from the test partition of split_v2:
  A  transliteration attack output (rule-romanized machine text)
  B  organic Banglish written by people (BanglishRev)            -- reference for "natural"
  C  machine text generated directly in Banglish
  D  code-mixing attack output (LLM code-mixed machine text)
Every item is shown as an excerpt of at most MAX_WORDS words (cut at a word boundary, marked
with " ..."), so long-form and short texts are judged on comparable amounts of text. Texts that
are refusals or clarification requests of the generator (English assistant phrasing, not Bangla)
are excluded from sampling, as are texts shorter than MIN_WORDS words and exact or near
duplicates (same first 80 characters; one copy kept).

Every rater gets the same 120 items in a different random order, under opaque item codes.
Outputs (private; they contain benchmark texts and the answer key):
  <out>/Naturalness_Rater_R1.xlsx, _R2.xlsx, _R3.xlsx   workbooks to send
  <out>/private/key.csv                                  item code -> source, sample_id
  <out>/private/issued_manifest.csv                      SHA-256 of every issued workbook
  <out>/private/issued/                                  untouched copies of the issued workbooks
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import SEED, load_corpus, load_split

N_PER_SOURCE = 30
MAX_WORDS = 50
MIN_WORDS = 20
RATERS = ["R1", "R2", "R3"]
REFUSAL = re.compile(r"I'd be happy|I can't|I cannot|I'm sorry|I am sorry|Could you (?:please )?"
                     r"(?:tell|specify|provide)|I notice (?:you|your)|As an AI|I'm not able|"
                     r"I don't have|your request", re.I)
SOURCES = {"A": "transliteration attack (rule-romanized machine text)",
           "B": "organic Banglish (human)",
           "C": "machine text generated directly in Banglish",
           "D": "code-mixing attack (machine text)"}

INSTRUCTIONS = [
    "BanglaMGT naturalness rating - instructions",
    "",
    "You will read 120 short texts. They are written in Bangla script, in romanized Bangla",
    "(Bangla typed with English letters, 'Banglish'), or in a mix of Bangla and English.",
    "Some were written by people, some were produced or changed by computer programs.",
    "You are NOT asked to guess which is which.",
    "",
    "For every text, answer two questions in the yellow cells:",
    "",
    "1. Naturalness (1-5): Could a Bangla speaker naturally have written it like this -",
    "   with this spelling, word choice and mixing of languages - for example in a post,",
    "   comment, review or message?",
    "     5 = completely natural, typical of how people write",
    "     4 = mostly natural, small oddities",
    "     3 = somewhat unnatural, a person might write it but it is unusual",
    "     2 = mostly unnatural, few people would write it like this",
    "     1 = clearly unnatural, nobody would write it like this",
    "   Judge only HOW the text is written, not its topic, its length or whether you agree",
    "   with it. Many texts are excerpts and end with '...'; this is not an error.",
    "",
    "2. Meaning clear (Yes/No): Can you understand what the text means?",
    "",
    "You may add a short comment (optional), for example on a spelling that looks wrong.",
    "",
    "Please work alone, without any AI tool, translator, search engine or detector, and",
    "do not discuss the texts with the other raters. Rate the texts in the order given.",
    "Take about 20-30 seconds per text; the whole task takes about 45-60 minutes and can be",
    "split into several sessions. Do not change the item codes or the texts.",
    "",
    "When you have finished, save the file under its original name and return it",
    "to the researcher. Do not edit it after returning it.",
]


def excerpt(text: str) -> tuple[str, int, bool]:
    w = text.split()
    if len(w) <= MAX_WORDS:
        return " ".join(w), len(w), False
    return " ".join(w[:MAX_WORDS]) + " ...", MAX_WORDS, True


def pools() -> dict[str, pd.DataFrame]:
    df = load_corpus("t1").merge(load_split()[["sample_id", "split"]], on="sample_id")
    te = df[(df.split == "test") & (df.n_words >= MIN_WORDS)]
    te = te[~te.text.str.contains(REFUSAL)]
    # one copy of each text: drop exact and near duplicates (same first 80 characters)
    te = te.assign(_head=te.text.str[:80]).drop_duplicates("_head").drop(columns="_head")
    return {"A": te[(te.attack == "translit") & (te.label == 1)],
            "B": te[(te.attack == "clean") & (te.domain == "banglish") & (te.label == 0)],
            "C": te[(te.attack == "clean") & (te.domain == "banglish") & (te.label == 1)],
            "D": te[(te.attack == "codemix") & (te.label == 1)]}


def write_workbook(path: Path, rater: str, items: pd.DataFrame) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill, Protection
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    for i, line in enumerate(INSTRUCTIONS, 1):
        ins.cell(i, 1, line).font = Font(bold=(i == 1), size=12 if i == 1 else 11)
    ins.column_dimensions["A"].width = 100
    ins.cell(len(INSTRUCTIONS) + 2, 1, f"Rater: {rater}").font = Font(bold=True)

    ws = wb.create_sheet("Ratings")
    head = ["No.", "Item code", "Text", "Naturalness (1-5)", "Meaning clear (Yes/No)",
            "Comment (optional)"]
    for j, h in enumerate(head, 1):
        c = ws.cell(1, j, h)
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for col, w in zip("ABCDEF", [6, 10, 90, 14, 14, 30]):
        ws.column_dimensions[col].width = w
    yellow = PatternFill("solid", fgColor="FFF2CC")
    dv_n = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True,
                          showDropDown=False, showErrorMessage=True, errorTitle="Naturalness",
                          error="Choose a value from 1 to 5 from the list.")
    dv_m = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True,
                          showDropDown=False, showErrorMessage=True, errorTitle="Meaning clear",
                          error="Choose Yes or No from the list.")
    ws.add_data_validation(dv_n)
    ws.add_data_validation(dv_m)
    for i, r in enumerate(items.itertuples(), 2):
        ws.cell(i, 1, i - 1)
        ws.cell(i, 2, r.code)
        t = ws.cell(i, 3, r.excerpt)
        t.alignment = Alignment(wrap_text=True, vertical="top")
        for j in (4, 5, 6):
            c = ws.cell(i, j)
            c.fill = yellow
            c.protection = Protection(locked=False)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        dv_n.add(f"D{i}")
        dv_m.add(f"E{i}")
        ws.row_dimensions[i].height = max(45, 15 * (len(r.excerpt) // 110 + 1))
    ws.freeze_panes = "D2"
    ws.protection.sheet = True  # texts and codes locked; rating cells editable (no password)
    ins.protection.sheet = True
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "private").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED + 19)
    rows = []
    for src, pool in pools().items():
        assert len(pool) >= N_PER_SOURCE, (src, len(pool))
        pick = pool.sample(N_PER_SOURCE, random_state=int(rng.integers(1 << 31)))
        for r in pick.itertuples():
            ex, nw, cut = excerpt(r.text)
            rows.append(dict(source=src, sample_id=r.sample_id, domain=r.domain,
                             generator=r.generator, excerpt=ex, excerpt_words=nw, truncated=cut))
    items = pd.DataFrame(rows)
    codes = rng.permutation(len(items)) + 1
    items["code"] = [f"N{c:03d}" for c in codes]
    items.drop(columns="excerpt").to_csv(out / "private" / "key.csv", index=False)

    man = []
    for k, rater in enumerate(RATERS):
        order = np.random.default_rng(SEED + 100 + k).permutation(len(items))
        p = out / f"Naturalness_Rater_{rater}.xlsx"
        write_workbook(p, rater, items.iloc[order])
        (out / "private" / "issued").mkdir(exist_ok=True)
        (out / "private" / "issued" / p.name).write_bytes(p.read_bytes())  # reference copy
        man.append(dict(file=p.name, rater=rater, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                        first_codes=" ".join(items.iloc[order].code.head(5))))
    pd.DataFrame(man).to_csv(out / "private" / "issued_manifest.csv", index=False)
    print(items.groupby("source").agg(n=("code", "size"), words=("excerpt_words", "mean"),
                                      truncated=("truncated", "mean")).round(2).to_string())
    print("written:", [m["file"] for m in man])


if __name__ == "__main__":
    main()
