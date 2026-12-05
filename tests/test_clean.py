from collections import Counter

from banglamgt.corpus.clean import clean_document

# ~40-word Bangla base sentence block, repeated to reach valid length
_SENT = "আমি বাংলায় কথা বলি এবং প্রতিদিন সকালে খবরের কাগজ পড়ি। "


def _valid_doc(n_repeat: int = 30) -> str:
    # every 5-gram window must contain a unique token, else the spam filter
    # (correctly) rejects the doc — interleave the index throughout each sentence
    parts = [f"অংশ {i} এই লেখায় {i}তম নতুন তথ্য {i} নম্বরে যোগ করে।" for i in range(n_repeat)]
    return " ".join(parts)


class TestCleanDocument:
    def test_accepts_valid_bangla(self):
        stats = Counter()
        out = clean_document(_valid_doc(), stats=stats)
        assert out is not None
        assert stats["accepted"] == 1

    def test_rejects_too_short(self):
        stats = Counter()
        assert clean_document("ছোট লেখা। খুব ছোট। তিন বাক্য।", stats=stats) is None
        assert stats["reject_length"] == 1

    def test_truncates_overlong_at_sentence_boundary(self):
        out = clean_document(_valid_doc(200))
        assert out is not None
        assert len(out.split()) <= 500
        assert out.endswith("।")

    def test_rejects_pii(self):
        doc = _valid_doc() + " যোগাযোগ: 01712345678"
        stats = Counter()
        assert clean_document(doc, stats=stats) is None
        assert stats["reject_pii"] == 1

    def test_rejects_wrong_script_for_bn_track(self):
        english = "This is an English sentence. " * 40
        stats = Counter()
        assert clean_document(english, track="bn", stats=stats) is None
        assert stats["reject_script"] == 1

    def test_rejects_spam_repetition(self):
        doc = _SENT * 40  # identical sentence repeated -> repeated 5-grams
        stats = Counter()
        assert clean_document(doc, stats=stats) is None
        assert stats["reject_spam"] == 1
