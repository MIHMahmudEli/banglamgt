from banglamgt.features.stylometry import F2_KEYS, F4_KEYS, stylometry_features

BANGLA = "আমি বাংলায় গান গাই। আমার সোনার বাংলা, আমি তোমায় ভালোবাসি। এই দেশ আমার প্রাণ।"
BANGLISH = "ami banglay gan gai. amar sonar bangla, ami tomay bhalobasi. ei desh amar pran."
MIXED = "আমি office এ যাচ্ছি but দেরি হয়ে গেছে। traffic onek beshi today।"


class TestStylometry:
    def test_returns_all_keys(self):
        f = stylometry_features(BANGLA)
        assert set(F2_KEYS).issubset(f) and set(F4_KEYS).issubset(f)

    def test_script_fractions(self):
        assert stylometry_features(BANGLA)["scr_bangla_frac"] > 0.9
        assert stylometry_features(BANGLISH)["scr_latin_frac"] > 0.9

    def test_mixed_has_switches(self):
        f = stylometry_features(MIXED)
        assert f["scr_switch_rate"] > 0
        assert 0.1 < f["scr_bangla_frac"] < 0.9

    def test_structural_features_script_independent(self):
        # burstiness/ttr are defined the same way regardless of script -> both finite
        for txt in (BANGLA, BANGLISH):
            f = stylometry_features(txt)
            assert f["sty_ttr"] > 0 and f["sty_burstiness"] >= 0

    def test_empty_text_safe(self):
        f = stylometry_features("")
        assert all(isinstance(v, float) for v in f.values())

    def test_ttr_bounded(self):
        f = stylometry_features(BANGLA)
        assert 0 <= f["sty_ttr"] <= 1
        assert 0 <= f["sty_distinct2"] <= 1
