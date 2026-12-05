"""API generator clients: disk cache, retry with backoff, cost meter.

Keys come from environment / .env (GOOGLE_API_KEY, GROQ_API_KEY, OPENAI_API_KEY).
Every response is cached on disk keyed by (model, params, prompt) so re-runs are free
and generation is resumable by construction.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from banglamgt.generation.base import GenConfig, Generator, GenResult
from banglamgt.utils.registry import GENERATORS

CACHE_DIR = Path("data/generated/_cache")
MAX_RETRIES = 5


class DiskCache:
    def __init__(self, root: Path = CACHE_DIR):
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    @staticmethod
    def key(model_id: str, cfg: GenConfig, prompt: str) -> str:
        blob = json.dumps([model_id, cfg.as_dict(), prompt], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def put(self, key: str, value: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class _ApiGenerator(Generator):
    """Shared cache/retry shell; subclasses implement _call."""

    def __init__(self, cache: DiskCache | None = None):
        self.cache = cache or DiskCache()

    def _call(self, prompt: str, cfg: GenConfig) -> str:  # raises on failure
        raise NotImplementedError

    def generate(self, prompt: str, cfg: GenConfig | None = None) -> GenResult:
        cfg = cfg or GenConfig()
        key = DiskCache.key(self.model_id, cfg, prompt)
        if (hit := self.cache.get(key)) is not None:
            return GenResult(hit["text"], ok=True, meta={"cached": True, "model": self.model_id})

        delay = 2.0
        last_err = "unknown"
        for attempt in range(MAX_RETRIES):
            try:
                t0 = time.time()
                text = self._call(prompt, cfg)
                if not text or not text.strip():
                    raise ValueError("empty response")
                self.cache.put(key, {"text": text, "model": self.model_id})
                return GenResult(
                    text,
                    ok=True,
                    meta={
                        "cached": False,
                        "model": self.model_id,
                        "latency_s": round(time.time() - t0, 2),
                        "attempt": attempt,
                    },
                )
            except Exception as e:  # noqa: BLE001 — API errors are values here
                last_err = f"{type(e).__name__}: {e}"
                # a per-DAY quota error will not clear within this run — retrying
                # just burns time; signal the runner to abort the whole batch
                if "PerDay" in last_err or "PerProjectPerDay" in last_err:
                    return GenResult(
                        None,
                        ok=False,
                        error=f"daily_quota: {last_err[:200]}",
                        meta={"model": self.model_id},
                    )
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return GenResult(None, ok=False, error=last_err, meta={"model": self.model_id})


@GENERATORS.register("gemini")
class GeminiGenerator(_ApiGenerator):
    name = "gemini"
    # Free-tier daily caps (checked 2026-07-07): 2.0-flash = 0, 2.5-flash = 20/day
    # (unusable for 4K+ generations), 2.5-flash-lite ≈ 1000/day. Preview models are
    # excluded: they get retired and break reproducibility.
    model_id = "gemini-2.5-flash-lite"

    def _call(self, prompt: str, cfg: GenConfig) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client()  # reads GOOGLE_API_KEY
        resp = client.models.generate_content(
            model=self.model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_output_tokens=cfg.max_tokens,
                # thinking tokens count against max_output_tokens and add nothing
                # for plain text generation — keep the full budget for output
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        return resp.text


@GENERATORS.register("llama8b")
class GroqLlamaGenerator(_ApiGenerator):
    name = "llama8b"
    model_id = "llama-3.1-8b-instant"

    def _call(self, prompt: str, cfg: GenConfig) -> str:
        from groq import Groq

        client = Groq()  # reads GROQ_API_KEY
        resp = client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
        )
        return resp.choices[0].message.content


@GENERATORS.register("claude")
class ClaudeCLIGenerator(_ApiGenerator):
    """Claude via the Claude Code CLI headless mode (`claude -p`) — runs on the
    user's subscription, no API key. Trade-offs (documented in the paper): no
    temperature/top_p control (provider defaults), throughput ~1 gen/5-15s, and
    it shares the subscription's usage window with interactive dev sessions.
    """

    name = "claude"
    model_id = "claude-haiku-4-5"  # pin: `--model haiku` alias, verified 2026-07-07

    def _call(self, prompt: str, cfg: GenConfig) -> str:
        import subprocess

        proc = subprocess.run(
            ["claude", "-p", prompt, "--model", "haiku"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI exit {proc.returncode}: {proc.stderr[:200]}")
        return proc.stdout.strip()


class _OpenAICompatGenerator(_ApiGenerator):
    """Shared shell for OpenAI-compatible endpoints (Mistral, Cerebras, ...)."""

    base_url: str
    api_key_env: str

    def _call(self, prompt: str, cfg: GenConfig) -> str:
        import os

        from openai import OpenAI

        client = OpenAI(base_url=self.base_url, api_key=os.environ[self.api_key_env])
        resp = client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
        )
        return resp.choices[0].message.content


@GENERATORS.register("mistral")
class MistralGenerator(_OpenAICompatGenerator):
    """Mistral La Plateforme Experiment tier (~1B tokens/month free, 2026-07)."""

    name = "mistral"
    model_id = "mistral-small-latest"  # resolved version logged by provider response
    base_url = "https://api.mistral.ai/v1"
    api_key_env = "MISTRAL_API_KEY"


@GENERATORS.register("gptoss")
class CerebrasGptOssGenerator(_OpenAICompatGenerator):
    """Cerebras free tier (~1M tokens/day). 2026-07 lineup has no Llama; gpt-oss-120b
    chosen after Bangla probe (pure Bangla, best length adherence vs glm/gemma) —
    the open-weights frontier-class generator."""

    name = "gptoss"
    model_id = "gpt-oss-120b"
    base_url = "https://api.cerebras.ai/v1"
    api_key_env = "CEREBRAS_API_KEY"


@GENERATORS.register("gpt4omini")
class OpenAIGenerator(_ApiGenerator):
    name = "gpt4omini"
    model_id = "gpt-4o-mini"
    # rough $/1M tokens for the cost meter
    usd_per_mtok_in = 0.15
    usd_per_mtok_out = 0.60

    def _call(self, prompt: str, cfg: GenConfig) -> str:
        from openai import OpenAI

        client = OpenAI()  # reads OPENAI_API_KEY
        resp = client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
        )
        return resp.choices[0].message.content
