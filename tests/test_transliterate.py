import numpy as np

from banglamgt.attacks.transliterate import TransliterationAttack, add_noise, romanize_word


class TestRomanizeWord:
    def test_common_words(self):
        # canonical Banglish spellings a native texter would recognize
        assert romanize_word("আমি") == "ami"
        assert romanize_word("বাংলা") == "bangla"
        assert romanize_word("আমার") == "amar"
        assert romanize_word("ভালো") == "bhalo"
        assert romanize_word("দেশ") == "desh"

    def test_conjunct_suppresses_vowel(self):
        # স্কুল -> skul (hasanta joins s+k)
        assert romanize_word("স্কুল") == "skul"

    def test_digits_and_dari(self):
        assert romanize_word("২০২৬।") == "2026."

    def test_english_passthrough(self):
        assert romanize_word("office") == "office"

    def test_no_bangla_remains(self):
        for w in ["চিকিৎসা", "বিশ্ববিদ্যালয়", "সংবাদ", "ঢাকা"]:
            out = romanize_word(w)
            assert not any("ঀ" <= c <= "৿" for c in out), (w, out)


class TestNoise:
    def test_p0_is_identity(self):
        rng = np.random.default_rng(0)
        assert add_noise("bhalobasha", 0.0, rng) == "bhalobasha"

    def test_p1_applies_rules(self):
        rng = np.random.default_rng(0)
        assert add_noise("phul", 1.0, rng) == "ful"
        assert add_noise("shesh", 1.0, rng) == "ses"

    def test_deterministic_given_seed(self):
        a = add_noise("bhalobasha", 0.5, np.random.default_rng(7))
        b = add_noise("bhalobasha", 0.5, np.random.default_rng(7))
        assert a == b


class TestAttack:
    BANGLA = "আমি বাংলায় গান গাই। আমার সোনার বাংলা, আমি তোমায় ভালোবাসি।"

    def test_output_fully_romanized(self):
        r = TransliterationAttack(0.3).attack(self.BANGLA, np.random.default_rng(1))
        assert r.ok
        assert r.meta["residual_bangla"] == 0.0

    def test_readable_banglish(self):
        r = TransliterationAttack(0.0).attack("আমি তোমায় ভালোবাসি", np.random.default_rng(1))
        assert r.text == "ami tomay bhalobasi"

    def test_length_ratio_sane(self):
        r = TransliterationAttack(0.3).attack(self.BANGLA, np.random.default_rng(1))
        assert 0.8 <= r.meta["len_ratio"] <= 2.5
