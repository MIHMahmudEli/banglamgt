import numpy as np

from banglamgt.evaluation.metrics import auroc
from banglamgt.evaluation.stats import delong_test, holm_bonferroni


class TestDeLong:
    def test_auc_matches_metric(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.ones(200), np.zeros(200)]
        a = np.r_[rng.normal(1, 1, 200), rng.normal(0, 1, 200)]
        b = rng.random(400)
        r = delong_test(y, a, b)
        assert abs(r["auc_a"] - auroc(y, a)) < 1e-6
        assert abs(r["auc_b"] - auroc(y, b)) < 1e-6

    def test_clear_difference_significant(self):
        rng = np.random.default_rng(1)
        y = np.r_[np.ones(300), np.zeros(300)]
        strong = np.r_[rng.normal(2, 1, 300), rng.normal(0, 1, 300)]  # high AUC
        weak = rng.random(600)  # ~0.5
        r = delong_test(y, strong, weak)
        assert r["delta"] > 0.2 and r["p"] < 0.01

    def test_identical_scores_not_significant(self):
        rng = np.random.default_rng(2)
        y = np.r_[np.ones(100), np.zeros(100)]
        s = np.r_[rng.normal(1, 1, 100), rng.normal(0, 1, 100)]
        r = delong_test(y, s, s.copy())
        assert abs(r["delta"]) < 1e-9
        assert r["p"] > 0.99


class TestHolm:
    def test_all_reject_when_tiny(self):
        assert holm_bonferroni([0.001, 0.002, 0.003]) == [True, True, True]

    def test_stepdown_stops(self):
        # 0.04 passes at 0.05/3? no: sorted [0.01,0.04,0.9]; 0.01<=0.0167 ok,
        # 0.04<=0.025? no -> stop
        assert holm_bonferroni([0.01, 0.04, 0.9]) == [True, False, False]
