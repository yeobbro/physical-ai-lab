import numpy as np

from minivla.env import MAX_STEPS, make_env
from minivla.expert import ScriptedExpert, rollout


def test_expert_success_rate_at_least_90_percent():
    wins = 0
    for s in range(20):
        env = make_env(seed=s)
        wins += rollout(env, ScriptedExpert(env), MAX_STEPS)[2]
    assert wins >= 18


def test_offset_expert_fails():
    env = make_env(seed=0)
    expert = ScriptedExpert(env, target_offset=np.array([0.08, 0.0, 0.0]))
    assert rollout(env, expert, MAX_STEPS)[2] is False


def test_rollout_returns_one_action_per_observation():
    env = make_env(seed=3)
    obs, actions, _ = rollout(env, ScriptedExpert(env), MAX_STEPS)
    assert len(obs) == len(actions) > 50
    assert actions[0].dtype == np.float32 and actions[0].shape == (6,)
