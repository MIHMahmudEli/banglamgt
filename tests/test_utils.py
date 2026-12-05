import json

from banglamgt.utils.io import config_hash, read_jsonl, verify_manifest, write_jsonl
from banglamgt.utils.registry import Registry
from banglamgt.utils.scriptcheck import is_bangla_dominant, is_latin_dominant, lang_profile
from banglamgt.utils.seeding import set_seed
from banglamgt.utils.textnorm import n_words, normalize, sentences

BANGLA = "আমি বাংলায় গান গাই। আমি বাংলার গান গাই।"
BANGLISH = "ami banglay gan gai, khub bhalo lage"
MIXED = "আমি office এ যাচ্ছি but দেরি হয়ে গেছে"


class TestScriptCheck:
    def test_pure_bangla(self):
        p = lang_profile(BANGLA)
        assert p["bangla"] > 0.99
        assert is_bangla_dominant(BANGLA)

    def test_banglish(self):
        assert is_latin_dominant(BANGLISH)
        assert not is_bangla_dominant(BANGLISH)

    def test_mixed_has_both(self):
        p = lang_profile(MIXED)
        assert 0.1 < p["bangla"] < 0.9
        assert 0.1 < p["latin"] < 0.9

    def test_empty_and_symbols(self):
        assert lang_profile("")["bangla"] == 0.0
        assert lang_profile("123 !!! ৯৯")["bangla"] == 0.0  # digits excluded

    def test_profile_sums_to_one(self):
        p = lang_profile(MIXED)
        assert abs(sum(p.values()) - 1.0) < 0.01


class TestSeeding:
    def test_reproducible(self):
        a = set_seed(42).random(5).tolist()
        b = set_seed(42).random(5).tolist()
        assert a == b

    def test_different_seeds_differ(self):
        assert set_seed(1).random(5).tolist() != set_seed(2).random(5).tolist()


class TestIO:
    def test_roundtrip_with_manifest(self, tmp_path):
        rows = [{"sample_id": "x-1", "text": BANGLA}, {"sample_id": "x-2", "text": MIXED}]
        p = write_jsonl(rows, tmp_path / "d.jsonl", producing_config={"a": 1})
        assert read_jsonl(p) == rows
        assert verify_manifest(p)
        manifest = json.loads((tmp_path / "d.manifest.json").read_text(encoding="utf-8"))
        assert manifest["rows"] == 2
        assert manifest["config_hash"] == config_hash({"a": 1})

    def test_manifest_detects_tamper(self, tmp_path):
        p = write_jsonl([{"a": 1}], tmp_path / "d.jsonl")
        p.write_text('{"a": 2}\n', encoding="utf-8")
        assert not verify_manifest(p)

    def test_config_hash_order_insensitive(self):
        assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


class TestRegistry:
    def test_register_and_get(self):
        reg = Registry("thing")

        @reg.register("foo")
        class Foo:
            pass

        assert reg.get("foo") is Foo
        assert reg.names() == ["foo"]

    def test_duplicate_raises(self):
        reg = Registry("thing")
        reg.register("x")(object)
        try:
            reg.register("x")(object)
            raise AssertionError("expected KeyError")
        except KeyError:
            pass


class TestTextNorm:
    def test_strips_urls_and_whitespace(self):
        out = normalize("দেখুন   https://example.com   এখানে")
        assert "http" not in out
        assert "  " not in out

    def test_bangla_sentence_split_on_dari(self):
        assert len(sentences(BANGLA)) == 2

    def test_n_words(self):
        assert n_words("আমি বাংলায় গান গাই") == 4
