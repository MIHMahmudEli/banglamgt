"""Generator interface. All clients return GenResult; failures are values,
not exceptions, so the runner can log and sweep them later."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class GenResult:
    text: str | None
    ok: bool
    error: str | None = None
    meta: dict = field(default_factory=dict)  # model, latency_s, tokens, cached


@dataclass
class GenConfig:
    temperature: float = 0.9
    top_p: float = 0.95
    # Bangla fertility is ~4-6 subword tokens/word on English-centric tokenizers,
    # so 500 Bangla words needs ~3000 tokens (900 silently truncates at ~200 words)
    max_tokens: int = 3500

    def as_dict(self) -> dict:
        return {"temperature": self.temperature, "top_p": self.top_p, "max_tokens": self.max_tokens}


class Generator(ABC):
    name: str  # roster id, e.g. "gemini", "llama8b"
    model_id: str  # exact model version string, logged in gen-config sidecar

    @abstractmethod
    def generate(self, prompt: str, cfg: GenConfig) -> GenResult: ...
