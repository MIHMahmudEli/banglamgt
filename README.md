# BanglaMGT

**Benchmark and code for detecting machine-generated text in Bangla — in native script,
romanized ("Banglish") and Bangla–English code-mixed writing.**

[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-banglamgt--data-yellow)](https://huggingface.co/datasets/MohsinElis/banglamgt-data)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-banglamgt--detector-blue)](https://huggingface.co/spaces/MohsinElis/banglamgt-detector)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

This repository accompanies the paper *Script Matters: Robust Detection of Machine-Generated
Text in Bangla Online Content Across Native, Romanized and Code-Mixed Scripts*. It contains

- **BanglaMGT-Bench** construction code: human-corpus collection and cleaning, topic-conditioned
  generation with five LLMs, and four evasion attacks (paraphrasing, back-translation,
  code-mixing and a rule-based transliteration attack);
- **detectors**: zero-shot scorers (log-perplexity, log-rank, Fast-DetectGPT) over seven
  scoring LMs, fine-tuned encoders, and **SARD**, a script-aware detector built on
  tokenizer-free stylometric and script-structure features;
- the **evaluation protocol** used in the paper: a canonical split grouped by source document,
  validation-calibrated low-FPR thresholds, and script-matched evaluation of transliteration.

The benchmark data, per-text detector scores and predictions are on the Hugging Face Hub:
[`MohsinElis/banglamgt-data`](https://huggingface.co/datasets/MohsinElis/banglamgt-data).

## The benchmark at a glance

| | |
|---|---|
| Domains | Wikipedia, news, blog/QA, short social-media posts, Banglish e-commerce reviews |
| Human documents | 1,000 topic sources + 4,000 additional negatives |
| Generators | gpt-oss-120b, Mistral Small, Llama-3.1-8B, Claude Haiku 4.5, Gemini 2.5 Flash-Lite |
| Machine documents | 2,851 (topic- and length-matched; the generator never sees the human text) |
| Attacks | paraphrase (1,794), back-translation (2,306), code-mixing (2,120), transliteration (2,275) |
| Attacked human controls | 197 romanized, 171 code-mixed |
| Core benchmark size | 12,714 texts |

## Installation

```bash
git clone https://github.com/MIHMahmudEli/banglamgt.git
cd banglamgt
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[eval,dev]"
pytest                                               # unit tests
```

Optional extras: `corpus` (rebuilding the human corpus), `gen` (LLM API clients),
`attacks`, and `gpu` (scoring LMs and encoder fine-tuning).

## Getting the data

```bash
huggingface-cli download MohsinElis/banglamgt-data --repo-type dataset --local-dir data/benchmark
```

Social-domain human texts come from SentNoB (CC BY-ND 4.0) and are not redistributed. Rebuild
them exactly from the public SentNoB release and verify them against the published hashes:

```bash
pip install -e ".[corpus]"
python scripts/regenerate_restricted.py --data data/benchmark
```

## Reproducing the evaluation

All analyses below run on a CPU from the released texts and cached scores.

```bash
cd scripts/evaluation
python audit_corpus.py                  # lineage, counts and length statistics
python make_split_v2.py                 # canonical split -> splits/split_v2.csv
python eval_zeroshot_scriptmatched.py   # zero-shot detectors, script-matched protocols
python zeroshot_by_generator.py         # zero-shot AUROC per generator (Table 9)
python zeroshot_testpartition.py        # zero-shot check on the test partition only
python eval_encoders_heldout.py         # fine-tuned encoders on held-out parents only
python sard_v2.py                       # SARD-full / SARD-lite, length control, in-domain
python sard_v2_extra.py                 # feature-group ablation, leave-one-generator-out, cross-domain
python adaptive_v2.py                   # adaptive stylometric attack on SARD-lite
python labse_validity.py                # post hoc LaBSE meaning-preservation audit (needs [gpu])
python rq3_fragmentation.py             # tokenizer fragmentation and permutation correlations
python eval_encoders_v2.py              # summarise encoder runs in results/v2/encoders_v2/
python sard_scores_v2.py                # per-text SARD scores and thresholds -> results/v2/sard_v2_scores.parquet
python length_matched_summary.py        # all detectors on the 430 length-matched pairs -> results/v2/length_matched_summary.csv
python near_duplicate_audit.py          # exact near-duplicate audit -> results/v2/near_duplicate_audit.json
python dedup_sensitivity.py --build-list # leaked test texts -> results/v2/dedup_excluded_ids.csv
python romanizer_overlap.py             # spelling agreement of the two romanizers -> results/v2/romanizer_overlap.json
python fig_rq3.py                       # RQ3 figure
python fig_revision.py                  # all other data figures of the paper -> figures/
python fig_supplementary.py             # supplementary figures S1-S7 -> figures/supplementary/
python fig_additions.py                 # corpus, naturalness and cost-robustness figures -> figures/
```

Every data figure of the paper is produced by these four figure scripts from the files in
`results/v2/`, the cached zero-shot scores, the released corpus and `human_study/per_annotator_results.csv`
(set `FIG_PNG=1` for PNG previews, `BANGLAMGT_FIG` to change the output folder).

The human study is reported per annotator: `human_study/per_annotator_results.csv` holds the
five rows of the paper's human-study table. Item-level annotation workbooks are not released;
`human_study_v2.py` is the scoring script used to verify them (it checks that every accuracy
is an integer count and equals the mean of AI recall and human true-negative rate).

GPU steps (run on a Kaggle T4; their outputs are shipped in `results/v2/`, so the CPU scripts
above do not need them):

```bash
python train_encoders_v2.py --models xlmr banglabert --seeds 42 43 44   # baseline encoders
python train_encoders_v2.py --augment                                    # + romanized copies (attack's romanizer)
python train_encoders_v2.py --augment --augment-romanizer independent    # + romanized copies (independent romanizer)
python rq3_dropout_gpu.py --models qwen7b bloom7b                        # BPE-dropout, fixed scoring model
python length_matched_gpu.py zeroshot --models qwen7b bloom7b bloomz7b xglm mgpt mistral7b gpt2large
python length_matched_gpu.py encoder --run xlmr_s42                     # after train_encoders_v2.py
```

For the length-matched encoder scores the encoders were retrained with the same recipe and
seeds (the revision checkpoints were not kept), into a fresh `BANGLAMGT_OUT` so that the
shipped runs in `results/v2/encoders_v2/` are not overwritten. Their predictions are in
`results/v2/length_matched_runs/`, and `results/v2/length_matched_repro.csv` compares their
clean-test AUROC with the reported runs (largest difference 0.0008).

Inference cost (the paper's cost table and cost-robustness figure) was measured with
`notebooks/cost_measure.ipynb` on one Kaggle T4 GPU (SARD timed on the CPU) for 100 test documents,
20 per domain, whose ids are in `results/v2/cost_sample_ids.csv`; the notebook reads them, with
their texts, from `cost_sample.parquet` and the two SARD models of `results/v2/models/`. The
measurements are in `results/v2/cost_measurements.json`.

`backtranslit_baseline.py` applies Avro back-transliteration to the encoder checkpoints of
the originally submitted version; those checkpoints are not part of this repository, but
its per-text scores are (`results/v2/backtranslit_scores.parquet`). Run
`python <script>.py --help` for every option.

Outputs are written to `results/v2/` (override with `BANGLAMGT_OUT`). After `regenerate_restricted.py`, every released
analysis is reproduced exactly, with one exception: 36 code-mixed Social-domain human controls
are LLM rewrites of CC BY-ND text that can be neither redistributed nor regenerated, so
`make_split_v2.py` yields the shipped split minus those 36 rows (all other assignments are
identical), and the SARD-lite AUROC against code-mixed human controls (19 instead of 22 test
controls) differs by less than 0.01.

### Generator refusals

134 of the 2,851 clean machine texts are not Banglish. They are English replies of Claude Haiku 4.5 in the
code-mixed domain that ask which product to review: 95 train, 22 validation and 17 test texts. They
remain in the benchmark, labelled machine-written, and their ids are listed in
`results/v2/refusal_excluded_ids.csv`. `results/v2/sens_refusals/` holds every CPU analysis
repeated without them (SARD retrained). `refusal_sensitivity.csv` compares each changed value
with the reported one, and `generator_fastdetectgpt.csv` gives Fast-DetectGPT AUROC per generator
with and without them (the refusals cause Claude's low pooled AUROC: 0.531, against 0.740 without
them). To exclude them in your own runs, set `BANGLAMGT_EXCLUDE` to that file;
the docstring of `scripts/evaluation/refusal_sensitivity.py` gives the full procedure.

### Near-duplicates

The cleaning pipeline applied no near-duplicate filter. `near_duplicate_audit.py` computes the
exact Jaccard similarity of character 5-gram sets (threshold 0.8): four pairs of identical human
posts in the Social domain, and 389 of the 2,851 clean machine texts with a near-duplicate, 363 of
them generated in Banglish (the topic extractor keeps only Bangla-script words, so most Banglish
prompts named no product). 53 of the 430 machine test texts have a near-duplicate in the training
partition. `results/v2/dedup_excluded_ids.csv` lists them, the duplicated human test post and
every test text descending from them (69 ids); `results/v2/sens_dedup/` holds the trained detectors
re-evaluated without them, and `sens_dedup/dedup_sensitivity.csv` compares each value with the
reported one (the docstring of `dedup_sensitivity.py` gives the commands). Results on native-script,
attacked and romanized text change by at most 0.003 AUROC; SARD results on text generated
directly in Banglish are optimistic (SARD-full 0.963 and SARD-lite, trained with the extra
human documents, 0.930 instead of 0.984 and 0.966 AUROC).

### Naturalness rating

Three native Bangla speakers (AIUB students, unpaid volunteers) rated how natural 120 texts read (1-5)
and whether their meaning was
clear: 30 each of transliteration-attack output, organic Banglish, machine text generated directly
in Banglish and code-mixing-attack output, drawn from the test partition under a fixed seed
(`scripts/evaluation/naturalness_items.py`; instructions in `human_study/INSTRUCTIONS_naturalness.md`).
`results/v2/naturalness_ratings.csv` holds the 360 anonymised ratings (rater codes R1-R3, item code,
`sample_id`, source); `naturalness_summary.csv` and `naturalness_agreement.csv` are the paper's table
and Krippendorff's ordinal alpha, produced by `scripts/evaluation/naturalness_score.py`. The rating
workbooks themselves are not released because they contain benchmark texts.

### Evaluation protocol

1. **One split for everything.** A human source document, its topic-matched machine texts
   and all attacked variants of any of them are assigned to the same partition (70/15/15 per
   domain). Attacked texts are evaluated only when their source document is in the test
   partition, so no attacked variant of a training text is ever scored (for near-duplicates
   among independently generated texts, see above).
2. **Thresholds from validation data.** Operating points (TPR at 1% FPR) use thresholds
   calibrated on validation human texts and frozen across all attacks.
3. **Script-matched transliteration.** Romanized machine text is compared with romanized
   human text — organic Banglish and human documents romanized with the same romanizer —
   in addition to mixed pools of native and romanized text on both sides. Comparing
   romanized machine text with native-script human text measures the change of script, not
   authorship, and is reported only as a diagnostic.
4. **Length control.** Paired truncation of each machine text and its source document to
   the shorter length (applied to SARD, all seven zero-shot scoring models and the encoders),
   length-band breakdowns, and a length-matched training variant.

## Repository structure

```
src/banglamgt/
  corpus/         human-corpus sources and cleaning
  generation/     LLM clients, prompts and the resumable generation runner
  attacks/        paraphrase, code-mix, transliteration attacks and the validity filter
  detectors/      scoring-LM wrapper, zero-shot scores, supervised fine-tuning
  features/       tokenizer-free stylometry and script-structure features (SARD)
  evaluation/     metrics (AUROC, TPR@FPR, ASR) and statistical tests (DeLong, Holm)
  utils/          I/O with manifests, seeding, text normalisation, script detection
configs/corpus/   one YAML per human corpus build
scripts/          pipeline entry points (corpus, generation, attacks, human study)
scripts/evaluation/  split-v2 evaluation and revision analyses (CPU; GPU scripts marked)
notebooks/        GPU notebooks (scoring LMs, back-translation) used on Kaggle
splits/           canonical split and partition counts
results/v2/       evaluation outputs, per-text predictions and scores, trained SARD models (LightGBM)
human_study/      annotation instructions, per-annotator results (items: scripts/build_human_eval.py)
                  and naturalness-rating instructions
tests/            unit tests
```

## Building the benchmark from scratch

```bash
pip install -e ".[corpus,gen,attacks]"
python scripts/build_corpus.py --config configs/corpus/wiki_t1.yaml          # one per domain
python scripts/generate.py --generator mistral --domains wiki news qa_blog    # needs API keys
python scripts/attack.py --attack translit --generators mistral gptoss human
```

API keys are read from environment variables (`MISTRAL_API_KEY`, `GROQ_API_KEY`,
`CEREBRAS_API_KEY`, `GOOGLE_API_KEY`); see `src/banglamgt/generation/api_clients.py`.
Scoring with 7B LMs and back-translation run on one GPU with the notebooks in `notebooks/`.

## Responsible use

Machine-generated-text detectors make frequent errors on short, informal and romanized human
writing. The benchmark and detectors are released for research on robustness and fairness;
they must not be used as the sole basis for decisions about individual people. See the
dataset card for limitations.

## Citation

```bibtex
@misc{banglamgt2026,
  title  = {Script Matters: Robust Detection of Machine-Generated Text in Bangla Online
            Content Across Native, Romanized and Code-Mixed Scripts},
  author = {Jenny, Tasnim Bari and Hossain, Mohsin Ibna and Patwary, Md. Owafeeuzzaman and
            Hui, Liew Tze and Islam, Md. Reazul},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## Licence

Code: [MIT](LICENSE). Data: per-source licences, see the
[dataset card](https://huggingface.co/datasets/MohsinElis/banglamgt-data).
