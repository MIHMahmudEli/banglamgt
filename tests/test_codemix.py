import numpy as np

from banglamgt.attacks.codemix import CodeMixAttack
from banglamgt.generation.base import GenConfig, Generator, GenResult

BANGLA_IN = "আমি আজ অফিসে গিয়ে জরুরি বৈঠকে অংশ নিয়েছি। প্রকল্পের অগ্রগতি নিয়ে আলোচনা হয়েছে।"
MIXED_OUT = (
    "আমি আজ office এ গিয়ে urgent meeting এ অংশ নিয়েছি। project এর progress নিয়ে আলোচনা হয়েছে।"
)


class FakeGen(Generator):
    name = "fake"
    model_id = "fake-1"

    def __init__(self, reply: str, ok: bool = True):
        self.reply, self._ok = reply, ok

    def generate(self, prompt: str, cfg: GenConfig | None = None) -> GenResult:
        return GenResult(self.reply if self._ok else None, ok=self._ok, error=None)


class TestCodeMixAttack:
    def test_accepts_genuinely_mixed_output(self):
        r = CodeMixAttack(0.3, generator=FakeGen(MIXED_OUT)).attack(
            BANGLA_IN, np.random.default_rng(0)
        )
        assert r.ok
        assert 0.05 <= r.meta["latin_share"] <= 0.6

    def test_rejects_unmixed_output(self):
        # model ignored the instruction (llama8b behavior) -> gate must fail it
        r = CodeMixAttack(0.3, generator=FakeGen(BANGLA_IN)).attack(
            BANGLA_IN, np.random.default_rng(0)
        )
        assert not r.ok

    def test_rejects_full_translation(self):
        english = "I went to the office today and attended an urgent meeting about the project."
        r = CodeMixAttack(0.3, generator=FakeGen(english)).attack(
            BANGLA_IN, np.random.default_rng(0)
        )
        assert not r.ok

    def test_api_failure_propagates(self):
        r = CodeMixAttack(0.3, generator=FakeGen("", ok=False)).attack(
            BANGLA_IN, np.random.default_rng(0)
        )
        assert not r.ok
