from banglamgt.generation.api_clients import DiskCache
from banglamgt.generation.base import GenConfig
from banglamgt.generation.prompts import build_prompt, extract_topic

BANGLA_DOC = (
    "বাংলাদেশের অর্থনীতি গত দশকে উল্লেখযোগ্য প্রবৃদ্ধি অর্জন করেছে। "
    "পোশাক শিল্প রপ্তানি আয়ের প্রধান উৎস। প্রবাসী আয় অর্থনীতিতে বড় ভূমিকা রাখে। "
    "পোশাক শিল্প ও প্রবাসী আয় নিয়ে সরকার নতুন পরিকল্পনা করছে।"
)


class TestTopicExtraction:
    def test_title_wins(self):
        assert extract_topic(BANGLA_DOC, title="অর্থনীতির অগ্রগতি") == "অর্থনীতির অগ্রগতি"

    def test_keywords_are_not_sentences(self):
        topic = extract_topic(BANGLA_DOC)
        assert "।" not in topic  # no full sentences leaked
        assert 0 < len(topic.split(", ")) <= 5

    def test_keywords_skip_stopwords(self):
        topic = extract_topic(BANGLA_DOC)
        assert "এবং" not in topic.split(", ")


class TestBuildPrompt:
    def test_contains_topic_and_length(self):
        p = build_prompt("news", "পরীক্ষা", 250)
        assert "পরীক্ষা" in p and "250" in p and "news article" in p

    def test_banglish_variant(self):
        p = build_prompt("banglish", "পরীক্ষা", 150, banglish=True)
        assert "Banglish" in p

    def test_unknown_domain_raises(self):
        try:
            build_prompt("poetry", "x", 100)
            raise AssertionError("expected KeyError")
        except KeyError:
            pass


class TestDiskCache:
    def test_key_deterministic_and_param_sensitive(self):
        a = DiskCache.key("m", GenConfig(), "p")
        assert a == DiskCache.key("m", GenConfig(), "p")
        assert a != DiskCache.key("m", GenConfig(temperature=0.3), "p")
        assert a != DiskCache.key("m2", GenConfig(), "p")

    def test_roundtrip(self, tmp_path):
        c = DiskCache(tmp_path)
        assert c.get("abcd") is None
        c.put("abcd", {"text": "hi"})
        assert c.get("abcd") == {"text": "hi"}
