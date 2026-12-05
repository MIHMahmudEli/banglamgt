import numpy as np
from tests.test_codemix import BANGLA_IN, FakeGen

from banglamgt.attacks.paraphrase import ParaphraseAttack, _chunks

LONG_BANGLA = " ".join(f"বাক্য নম্বর {i} এখানে কিছু তথ্য দেওয়া হলো যা গুরুত্বপূর্ণ।" for i in range(40))


class TestChunking:
    def test_short_text_single_chunk(self):
        assert len(_chunks(BANGLA_IN)) == 1

    def test_long_text_multiple_chunks(self):
        cs = _chunks(LONG_BANGLA)
        assert len(cs) > 1
        # no sentence lost
        assert sum(len(c.split()) for c in cs) == len(LONG_BANGLA.split())

    def test_chunks_end_on_sentence_boundary(self):
        assert all(c.rstrip().endswith("।") for c in _chunks(LONG_BANGLA))


class TestParaphraseAttack:
    def test_accepts_valid_bangla_rewrite(self):
        rewrite = "আজ অফিসে গিয়ে আমি একটি জরুরি সভায় যোগ দিয়েছিলাম। প্রকল্পের অগ্রগতি বিষয়ে সেখানে কথা হয়।"
        r = ParaphraseAttack(generator=FakeGen(rewrite)).attack(BANGLA_IN, np.random.default_rng(0))
        assert r.ok
        assert r.meta["n_chunks"] == 1

    def test_rejects_english_rewrite(self):
        r = ParaphraseAttack(generator=FakeGen("An English rewrite of the text.")).attack(
            BANGLA_IN, np.random.default_rng(0)
        )
        assert not r.ok

    def test_rejects_over_shortened(self):
        r = ParaphraseAttack(generator=FakeGen("ছোট।")).attack(BANGLA_IN, np.random.default_rng(0))
        assert not r.ok

    def test_api_failure_propagates(self):
        r = ParaphraseAttack(generator=FakeGen("", ok=False)).attack(
            BANGLA_IN, np.random.default_rng(0)
        )
        assert not r.ok
