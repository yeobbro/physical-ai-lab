import numpy as np
import pytest

from minivla.env import HOME, MAX_STEPS
from minivla.evaluate import EvalResult, evaluate, wilson_interval
from minivla.expert import ScriptedExpert


class ExpertPolicy:
    """The scripted expert behind the policy interface evaluate() expects."""

    def reset(self, env):
        self.expert = ScriptedExpert(env)
        self.expert.reset()

    def __call__(self, obs):
        return self.expert.act(obs)


def test_wilson_50_of_100():
    lo, hi = wilson_interval(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3


def test_wilson_zero_successes():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and abs(hi - 0.1611) < 1e-3


def test_wilson_all_successes():
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and abs(lo - 0.8389) < 1e-3


def test_wilson_n_zero_raises():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_wilson_more_successes_than_trials_raises():
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_evaluate_with_expert_policy_succeeds_and_is_deterministic():
    first = evaluate(ExpertPolicy(), n_episodes=3, seed=100000, max_steps=MAX_STEPS)
    second = evaluate(ExpertPolicy(), n_episodes=3, seed=100000, max_steps=MAX_STEPS)
    assert isinstance(first, EvalResult)
    assert first.successes == second.successes == 3
    assert first.n == 3 and first.rate == 1.0
    assert (first.ci_low, first.ci_high) == wilson_interval(3, 3)


def test_policy_that_never_moves_scores_zero():
    result = evaluate(lambda obs: HOME.astype(np.float32), n_episodes=2, seed=100000, max_steps=40)
    assert result.successes == 0 and result.rate == 0.0 and result.ci_low == 0.0


def test_evaluate_saves_one_video_per_episode(tmp_path):
    evaluate(lambda obs: HOME.astype(np.float32), n_episodes=2, seed=100000, max_steps=10, video_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_000_fail.mp4", "episode_001_fail.mp4"]
