import numpy as np

from banglamgt.attacks.filter import ValidityFilter


class FakeEmbedder:
    """Deterministic: identical texts -> identical unit vectors; different -> orthogonal."""

    def encode(self, texts):
        vecs = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.normal(size=32)
            vecs.append(v / np.linalg.norm(v))
        return np.array(vecs)


PARENT = "আমি আজ অফিসে গিয়ে জরুরি বৈঠকে অংশ নিয়েছি এবং প্রকল্পের অগ্রগতি নিয়ে আলোচনা করেছি।"


class TestValidityFilter:
    def test_identical_pair_passes(self):
        f = ValidityFilter(embedder=FakeEmbedder())
        [r] = f.check_pairs([PARENT], [PARENT], attack="paraphrase")
        assert r.ok and r.sim is not None and r.sim > 0.99

    def test_unrelated_pair_fails_similarity(self):
        f = ValidityFilter(embedder=FakeEmbedder())
        other = " ".join(["ভিন্ন কথা আলাদা বিষয়"] * 5)
        [r] = f.check_pairs([PARENT], [other], attack="paraphrase")
        assert not r.ok
        assert any("labse_sim" in x for x in r.reasons)

    def test_translit_exempt_from_similarity(self):
        f = ValidityFilter(embedder=FakeEmbedder())
        translit = "ami aj offise giye jururi boithoke ongsho niyechi ebong kaj korechi."
        [r] = f.check_pairs([PARENT], [translit], attack="translit")
        assert r.ok and r.sim is None

    def test_length_ratio_gate(self):
        f = ValidityFilter(embedder=FakeEmbedder())
        [r] = f.check_pairs([PARENT], [PARENT + " " + PARENT], attack="translit")
        assert not r.ok
        assert any("len_ratio" in x for x in r.reasons)

    def test_retention_report(self):
        f = ValidityFilter(embedder=FakeEmbedder())
        results = f.check_pairs([PARENT, PARENT], [PARENT, "অন্য"], attack="paraphrase")
        rep = f.retention_report(results)
        assert rep["n"] == 2 and rep["kept"] == 1 and rep["retention"] == 0.5
