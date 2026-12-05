"""Resumable batch generation runner with QC gates.

Resumability comes from the client disk cache (same prompt+params = cache hit), so
re-running a partially completed job is free. QC failures are retried once with a
stronger instruction, then logged to _failures.jsonl — never silently dropped.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from pathlib import Path

from banglamgt.generation.base import GenConfig, Generator
from banglamgt.generation.prompts import TEMPLATE_ID, build_prompt, extract_topic
from banglamgt.utils.io import config_hash, write_jsonl
from banglamgt.utils.scriptcheck import lang_profile
from banglamgt.utils.textnorm import n_words, normalize

# lead-ins models prepend despite "no preamble" (extend during pilot)
_PREAMBLE_RES = [
    re.compile(r"^(এখানে|নিচে|অবশ্যই|নিশ্চয়ই)[^।\n]{0,80}[:।]\s*", re.UNICODE),
    re.compile(r"^(sure|here is|here's|certainly|okay)[^\n]{0,80}[:\n]\s*", re.IGNORECASE),
    re.compile(r"^\*\*[^\n]{0,100}\*\*\s*"),  # bold title line
    re.compile(r"^#+\s[^\n]{0,100}\n\s*"),  # markdown heading
]
_REFUSAL_RE = re.compile(r"(i can'?t|i cannot|unable to|as an ai|আমি পারছি না|দুঃখিত)", re.IGNORECASE)
STRONGER_SUFFIX = " Start directly with the first sentence of the text itself."


def strip_preamble(text: str) -> str:
    text = text.strip()
    for rx in _PREAMBLE_RES:
        text = rx.sub("", text).strip()
    return text


def qc_gate(text: str, target_words: int, banglish: bool, stats: Counter) -> str | None:
    """Return cleaned text or None with reason counted."""
    if _REFUSAL_RE.search(text[:200]):
        stats["qc_refusal"] += 1
        return None
    text = strip_preamble(normalize(text))
    profile = lang_profile(text)
    if banglish:
        if profile["latin"] < 0.6:
            stats["qc_script"] += 1
            return None
    elif profile["bangla"] < 0.85:
        stats["qc_script"] += 1
        return None
    nw = n_words(text)
    # floor is domain-relative: short domains (social_short/banglish) target 30-150w
    if not (0.4 * target_words <= nw <= 2.0 * target_words) or nw < 20:
        stats["qc_length"] += 1
        return None
    stats["qc_pass"] += 1
    return text


def run_generation(
    generator: Generator,
    human_rows: list[dict],
    domain: str,
    out_dir: str | Path,
    cfg: GenConfig | None = None,
    banglish: bool = False,
    limit: int | None = None,
) -> dict:
    """Generate one AI text per human row (topic-matched). Returns summary stats."""
    cfg = cfg or GenConfig()
    out_dir = Path(out_dir)
    stats: Counter = Counter()
    rows, failures = [], []

    gen_config = {
        "generator": generator.name,
        "model_id": generator.model_id,
        "template_id": TEMPLATE_ID,
        "sampling": cfg.as_dict(),
        "banglish": banglish,
        "date": date.today().isoformat(),
    }
    ghash = config_hash(gen_config)

    for i, h in enumerate(human_rows[: limit or len(human_rows)]):
        topic = extract_topic(h["text"], title=h.get("title"))
        target = h["n_words"]
        prompt = build_prompt(domain, topic, target, banglish=banglish)

        text = None
        daily_quota_hit = False
        for attempt, p in enumerate([prompt, prompt + STRONGER_SUFFIX]):
            r = generator.generate(p, cfg)
            if not r.ok:
                stats["api_fail"] += 1
                daily_quota_hit = r.error is not None and r.error.startswith("daily_quota")
                break
            text = qc_gate(r.text, target, banglish, stats)
            if text is not None:
                stats[f"ok_attempt_{attempt}"] += 1
                break
        if text is None:
            failures.append({"parent_id": h["sample_id"], "topic": topic, "reason": "qc/api"})
            if daily_quota_hit:
                stats["abort_daily_quota"] = 1
                break  # remaining rows resume free via cache on the next run
            continue

        rows.append(
            {
                "sample_id": f"{domain}-{generator.name}-{i:06d}",
                "text": text,
                "label": 1,
                "domain": domain,
                "title": None,
                "lang_profile": lang_profile(text),
                "n_words": n_words(text),
                "n_chars": len(text),
                "source": None,
                "generator": generator.name,
                "gen_config_hash": ghash,
                "attack": None,
                "parent_id": h["sample_id"],  # topic-parent (human doc), NOT text parent
                "attack_meta": None,
                "created": date.today().isoformat(),
            }
        )

    out = out_dir / generator.name / f"{domain}.jsonl"
    write_jsonl(rows, out, producing_config=gen_config)
    (out.parent / f"_config_{ghash}.json").write_text(
        __import__("json").dumps(gen_config, indent=2), encoding="utf-8"
    )
    if failures:
        write_jsonl(failures, out.parent / f"_failures_{domain}.jsonl")
    return {"written": len(rows), "failures": len(failures), **stats}
