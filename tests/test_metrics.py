import numpy as np

from banglamgt.evaluation.metrics import (
    attack_success_rate,
    auroc,
    bootstrap_ci,
    threshold_at_fpr,
    tpr_at_fpr,
)


class TestAUROC:
    def test_perfect_separation(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.8, 0.9])
        assert auroc(y, s) == 1.0

    def test_random_is_half(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 2000)
        s = rng.random(2000)
        assert abs(auroc(y, s) - 0.5) < 0.05

    def test_single_class_is_nan(self):
        assert np.isnan(auroc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])))

    def test_nan_scores_dropped(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, np.nan, 0.8, 0.9])
        assert not np.isnan(auroc(y, s))


class TestTPRatFPR:
    def test_perfect_detector(self):
        y = np.array([0] * 100 + [1] * 100)
        s = np.concatenate([np.zeros(100), np.ones(100)])
        assert tpr_at_fpr(y, s, 0.01) == 1.0

    def test_external_threshold(self):
        y = np.array([1, 1, 1, 1])
        s = np.array([0.4, 0.6, 0.8, 0.9])
        # threshold 0.5 -> 3/4 above
        assert tpr_at_fpr(y, s, threshold=0.5) == 0.75

    def test_threshold_at_fpr_quantile(self):
        neg = np.linspace(0, 1, 101)
        # 1% FPR -> 99th percentile ~ 0.99
        assert abs(threshold_at_fpr(neg, 0.01) - 0.99) < 0.02


class TestBootstrap:
    def test_ci_brackets_point(self):
        rng = np.random.default_rng(1)
        y = np.array([0] * 200 + [1] * 200)
        s = np.concatenate([rng.normal(0, 1, 200), rng.normal(1.5, 1, 200)])
        point, lo, hi = bootstrap_ci(y, s, auroc, n_boot=300)
        assert lo <= point <= hi
        assert 0.5 < point < 1.0


class TestASR:
    def test_drop(self):
        assert abs(attack_success_rate(0.8, 0.2) - 0.75) < 1e-9

    def test_zero_clean_is_nan(self):
        assert np.isnan(attack_success_rate(0.0, 0.0))
