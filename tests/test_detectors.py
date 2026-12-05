import numpy as np

from banglamgt.detectors.base import TokenStats
from banglamgt.detectors.scoring_lm import stats_from_logits
from banglamgt.detectors.zeroshot import (
    all_scores,
    fast_detectgpt_score,
    log_perplexity_score,
    log_rank_score,
)


def _confident_logits(T=6, V=100, target_is_top=True):
    """Logits where the target token is the argmax (mimics low-perplexity AI text)."""
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(T, V))
    targets = rng.integers(0, V, size=T)
    if target_is_top:
        logits[np.arange(T), targets] += 20.0  # make target dominate
    return logits, targets


class TestStatsFromLogits:
    def test_shapes_and_ranges(self):
        logits, targets = _confident_logits()
        ts = stats_from_logits(logits, targets)
        assert ts.n_tokens == 6
        assert (ts.logprob <= 0).all()  # logprobs are non-positive
        assert (ts.rank >= 0).all()
        assert (ts.var >= 0).all()

    def test_confident_token_has_rank_zero_and_high_logprob(self):
        logits, targets = _confident_logits(target_is_top=True)
        ts = stats_from_logits(logits, targets)
        assert (ts.rank == 0).all()
        assert ts.logprob.mean() > -0.5  # near-certain -> logprob near 0

    def test_logsoftmax_matches_reference(self):
        logits, targets = _confident_logits(target_is_top=False)
        ts = stats_from_logits(logits, targets)
        # reference log-softmax at the target positions
        z = logits - logits.max(1, keepdims=True)
        ref = (z - np.log(np.exp(z).sum(1, keepdims=True)))[np.arange(len(targets)), targets]
        assert np.allclose(ts.logprob, ref, atol=1e-10)


class TestZeroShotScores:
    def test_direction_ai_scores_higher(self):
        # "AI-like" text: confident/top-ranked tokens; "human-like": diffuse
        ai = stats_from_logits(*_confident_logits(target_is_top=True))
        human = stats_from_logits(*_confident_logits(target_is_top=False))
        assert log_perplexity_score(ai) > log_perplexity_score(human)
        assert log_rank_score(ai) > log_rank_score(human)
        assert fast_detectgpt_score(ai) > fast_detectgpt_score(human)

    def test_empty_text_is_nan(self):
        empty = TokenStats(*[np.array([])] * 4)
        s = all_scores(empty)
        assert all(np.isnan(v) for v in s.values())

    def test_all_scores_keys(self):
        ts = stats_from_logits(*_confident_logits())
        assert set(all_scores(ts)) == {"logppl", "logrank", "fastdetectgpt"}
