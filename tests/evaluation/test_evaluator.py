"""Check the distinction between environment endings and evaluator cutoffs."""

import pytest
import torch

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.evaluator import Evaluator
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy


def make_components(row="SFG", limit=None):
    env = FrozenLakeEnv(desc=(row,), is_slippery=False, max_steps=limit)
    table = torch.zeros(len(row), 4)
    table[:, 2] = 1  # Always move right.
    return env, EpsilonGreedyPolicy(table, env.action_spec, epsilon=0.0)


@pytest.mark.parametrize(
    "row, env_limit, steps, length, reward, reason",
    [
        ("SFG", None, 2, 2, 1, "terminated"),
        ("SHG", None, 3, 1, 0, "terminated"),
        ("SFG", 1, 1, 1, 0, "truncated"),
        ("SFG", None, 1, 1, 0, "cutoff"),
    ],
)
def test_episode_summary(row, env_limit, steps, length, reward, reason):
    env, policy = make_components(row, env_limit)
    evaluator = Evaluator(env, policy, max_steps=steps)
    result = evaluator.evaluate(3)
    assert result.batch_size == (3,)
    assert result.device == env.device
    assert result["episode_length"].tolist() == [length] * 3
    assert result["episode_return"].tolist() == [reward] * 3
    for key in ("terminated", "truncated", "cutoff"):
        assert result[key].tolist() == [key == reason] * 3


@pytest.mark.parametrize("value, error", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_invalid_limits(value, error):
    env, policy = make_components()
    with pytest.raises(error, match="max_steps"):
        Evaluator(env, policy, max_steps=value)
    with pytest.raises(error, match="n_episodes"):
        Evaluator(env, policy).evaluate(value)
